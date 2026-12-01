"""
Run all enhanced CSE 158 Assignment 2 experiments reproducibly and export
structured metrics (models/*.csv, models/*.json) and figures (figures/*.png).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (  # noqa: E402
    AirlineRateBaseline,
    MajorityBaseline,
    MetadataBiasClassifier,
    TfidfRatingRegressor,
    TfidfTextClassifier,
)
from src.data_loader import (  # noqa: E402
    SUBRATING_COLS,
    assert_no_task1_leakage,
    find_dataset_csv,
    load_airline_reviews_dataset,
    make_splits,
    mask_recommendation_language,
    select_task1_dataframe,
)
from src.evaluate import (  # noqa: E402
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_by_segment,
    extract_top_text_features,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    paired_bootstrap_ci,
    plot_ablation_results,
    plot_confusion_and_calibration,
    plot_model_comparison,
    plot_robustness_masking,
    plot_roc_curves,
    plot_subgroup_reliability,
    plot_subrating_drivers,
    plot_temporal_generalization,
)
from src.models import (  # noqa: E402
    DOMAIN_LEXICONS,
    AirlineSegmentLatentFactor,
    HybridRecommendationClassifier,
    analyze_subrating_bivariate,
    analyze_subrating_drivers,
    extract_domain_features,
    get_domain_feature_names,
)

MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def tune_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_t1: pd.DataFrame,
    val_t1: pd.DataFrame,
) -> Dict[str, dict]:
    """Select key hyperparameters strictly on validation ROC-AUC / RMSE (never test)."""
    assert_no_task1_leakage(train_t1.columns, allow_target=True)
    assert_no_task1_leakage(val_t1.columns, allow_target=True)
    y_val = val_t1["recommended"].to_numpy()
    tuning_log: Dict[str, dict] = {}

    # 1. AirlineRateBaseline smoothing
    best_smooth, best_ll = 10.0, float("inf")
    for s in [2.0, 5.0, 10.0, 20.0, 40.0]:
        m = AirlineRateBaseline(smoothing=s).fit(train_t1)
        ll = compute_classification_metrics(y_val, m.predict_proba(val_t1))["log_loss"]
        if ll < best_ll:
            best_ll, best_smooth = ll, s
    tuning_log["Airline Rate"] = {"smoothing": best_smooth, "val_log_loss": round(best_ll, 4)}

    # 2. MetadataBiasClassifier C
    best_c_meta, best_auc_meta = 1.0, -1.0
    for c in [0.25, 0.5, 1.0, 2.0, 5.0]:
        m = MetadataBiasClassifier(C=c).fit(train_t1)
        auc = roc_auc_score(y_val, m.predict_proba(val_t1))
        if auc > best_auc_meta:
            best_auc_meta, best_c_meta = auc, c
    tuning_log["Metadata Bias (LR)"] = {"C": best_c_meta, "val_roc_auc": round(best_auc_meta, 4)}

    # 3. AirlineSegmentLatentFactor (n_factors, reg)
    best_lf, best_auc_lf = (8, 0.02), -1.0
    for k in [4, 8, 12]:
        for reg in [0.01, 0.02, 0.05]:
            m = AirlineSegmentLatentFactor(n_factors=k, reg=reg, n_epochs=25, seed=42).fit(train_t1)
            auc = roc_auc_score(y_val, m.predict_proba(val_t1))
            if auc > best_auc_lf:
                best_auc_lf, best_lf = auc, (k, reg)
    tuning_log["Airline-Segment LF"] = {
        "n_factors": best_lf[0],
        "reg": best_lf[1],
        "val_roc_auc": round(best_auc_lf, 4),
    }

    # 4. TfidfTextClassifier C (matched max_features=20000, min_df=3)
    best_c_txt, best_auc_txt = 2.0, -1.0
    for c in [0.5, 1.0, 2.0, 4.0]:
        m = TfidfTextClassifier(max_features=20000, min_df=3, C=c).fit(train_t1)
        auc = roc_auc_score(y_val, m.predict_proba(val_t1))
        if auc > best_auc_txt:
            best_auc_txt, best_c_txt = auc, c
    tuning_log["TF-IDF + LR"] = {"C": best_c_txt, "max_features": 20000, "val_roc_auc": round(best_auc_txt, 4)}

    # 5. HybridRecommendationClassifier C (matched max_features=20000, min_df=3)
    best_c_hyb, best_auc_hyb = 2.0, -1.0
    for c in [0.5, 1.0, 2.0, 4.0]:
        m = HybridRecommendationClassifier(max_features=20000, min_df=3, C=c).fit(train_t1)
        auc = roc_auc_score(y_val, m.predict_proba(val_t1))
        if auc > best_auc_hyb:
            best_auc_hyb, best_c_hyb = auc, c
    tuning_log["Hybrid (Meta+TFIDF+Lex)"] = {
        "C": best_c_hyb,
        "max_features": 20000,
        "val_roc_auc": round(best_auc_hyb, 4),
    }

    # 6. TfidfRatingRegressor alpha (separate Task 2 rating regression)
    val_rated = val_df.dropna(subset=["overall_rating"])
    best_alpha, best_rmse = 2.0, float("inf")
    for alpha in [0.5, 1.0, 2.0, 5.0]:
        reg_m = TfidfRatingRegressor(max_features=20000, min_df=3, alpha=alpha).fit(train_df)
        rmse = compute_regression_metrics(val_rated["overall_rating"].to_numpy(), reg_m.predict(val_rated))["rmse"]
        if rmse < best_rmse:
            best_rmse, best_alpha = rmse, alpha
    tuning_log["TF-IDF + Ridge (Rating)"] = {"alpha": best_alpha, "val_rmse": round(best_rmse, 4)}

    return tuning_log


def evaluate_suite(
    train_t1: pd.DataFrame,
    val_t1: pd.DataFrame,
    test_t1: pd.DataFrame,
    tuning: Dict[str, dict],
    split_name: str,
) -> tuple[pd.DataFrame, Dict[str, object], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Train all 6 Task 1 classifiers on stripped train_t1 and evaluate on val_t1 and test_t1."""
    assert_no_task1_leakage(train_t1.columns, allow_target=True)
    assert_no_task1_leakage(val_t1.columns, allow_target=True)
    assert_no_task1_leakage(test_t1.columns, allow_target=True)
    assert_no_task1_leakage(select_task1_dataframe(train_t1).columns, allow_target=False)

    models: Dict[str, object] = {
        "Majority": MajorityBaseline(),
        "Airline Rate": AirlineRateBaseline(smoothing=tuning["Airline Rate"]["smoothing"]),
        "Metadata Bias (LR)": MetadataBiasClassifier(C=tuning["Metadata Bias (LR)"]["C"]),
        "Airline-Segment LF": AirlineSegmentLatentFactor(
            n_factors=tuning["Airline-Segment LF"]["n_factors"],
            reg=tuning["Airline-Segment LF"]["reg"],
            n_epochs=25,
            seed=42,
        ),
        "TF-IDF + LR": TfidfTextClassifier(
            max_features=20000, min_df=3, C=tuning["TF-IDF + LR"]["C"]
        ),
        "Hybrid (Meta+TFIDF+Lex)": HybridRecommendationClassifier(
            max_features=20000, min_df=3, C=tuning["Hybrid (Meta+TFIDF+Lex)"]["C"]
        ),
    }

    y_test = test_t1["recommended"].to_numpy()
    rows = []
    val_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(train_t1)
        train_sec = time.perf_counter() - t0

        vp = model.predict_proba(val_t1)
        tp = model.predict_proba(test_t1)
        val_probs[name] = vp
        test_probs[name] = tp

        metrics = compute_classification_metrics(y_test, tp)
        metrics["model"] = name
        metrics["split"] = split_name
        metrics["train_time_sec"] = round(train_sec, 3)
        rows.append(metrics)

    cols = [
        "split",
        "model",
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "f1_macro",
        "log_loss",
        "brier_score",
        "ece",
        "train_time_sec",
    ]
    res_df = pd.DataFrame(rows)[cols].sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return res_df, models, val_probs, test_probs


def run_ablation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    C_val: float,
) -> pd.DataFrame:
    """Run controlled feature-group ablation with matched TF-IDF vocabulary & C."""
    configs = [
        ("Full Hybrid (Meta + TF-IDF + Domain)", dict(use_metadata=True, use_tfidf=True, use_domain=True, domain_mode="all")),
        ("Without Domain (Meta + TF-IDF)", dict(use_metadata=True, use_tfidf=True, use_domain=False, domain_mode="all")),
        ("Without Metadata (TF-IDF + Domain)", dict(use_metadata=False, use_tfidf=True, use_domain=True, domain_mode="all")),
        ("TF-IDF Only", dict(use_metadata=False, use_tfidf=True, use_domain=False, domain_mode="all")),
        ("Without TF-IDF (Meta + Domain)", dict(use_metadata=True, use_tfidf=False, use_domain=True, domain_mode="all")),
        ("Metadata Only", dict(use_metadata=True, use_tfidf=False, use_domain=False, domain_mode="all")),
        ("Domain Only (Length + Lexicon)", dict(use_metadata=False, use_tfidf=False, use_domain=True, domain_mode="all")),
        ("Lexicon Only (5 Pain-Point Counts)", dict(use_metadata=False, use_tfidf=False, use_domain=True, domain_mode="lexicon_only")),
    ]

    y_test = test_df["recommended"].to_numpy()
    probs_map: Dict[str, np.ndarray] = {}
    rows = []

    for label, kwargs in configs:
        t0 = time.perf_counter()
        m = HybridRecommendationClassifier(max_features=20000, min_df=3, C=C_val, **kwargs)
        m.fit(train_df)
        train_sec = time.perf_counter() - t0
        p = m.predict_proba(test_df)
        probs_map[label] = p
        met = compute_classification_metrics(y_test, p)
        met["variant"] = label
        met["train_time_sec"] = round(train_sec, 3)
        rows.append(met)

    df_ab = pd.DataFrame(rows)
    full_row = df_ab[df_ab["variant"].str.startswith("Full Hybrid")].iloc[0]
    full_probs = probs_map["Full Hybrid (Meta + TF-IDF + Domain)"]

    df_ab["delta_roc_auc"] = df_ab["roc_auc"] - float(full_row["roc_auc"])
    df_ab["delta_pr_auc"] = df_ab["pr_auc"] - float(full_row["pr_auc"])
    df_ab["delta_f1_macro"] = df_ab["f1_macro"] - float(full_row["f1_macro"])
    df_ab["delta_acc"] = df_ab["accuracy"] - float(full_row["accuracy"])

    # Paired bootstrap 95% CIs vs. Full Hybrid on identical held-out test samples
    ci_auc_lo, ci_auc_hi, ci_pr_lo, ci_pr_hi = [], [], [], []
    for label in df_ab["variant"]:
        if label == "Full Hybrid (Meta + TF-IDF + Domain)":
            ci_auc_lo.append(0.0)
            ci_auc_hi.append(0.0)
            ci_pr_lo.append(0.0)
            ci_pr_hi.append(0.0)
        else:
            b_auc = paired_bootstrap_ci(y_test, probs_map[label], full_probs, roc_auc_score, n_boot=1000, seed=42)
            b_pr = paired_bootstrap_ci(y_test, probs_map[label], full_probs, average_precision_score, n_boot=1000, seed=42)
            ci_auc_lo.append(b_auc["ci_low"])
            ci_auc_hi.append(b_auc["ci_high"])
            ci_pr_lo.append(b_pr["ci_low"])
            ci_pr_hi.append(b_pr["ci_high"])

    df_ab["delta_auc_ci95_low"] = ci_auc_lo
    df_ab["delta_auc_ci95_high"] = ci_auc_hi
    df_ab["delta_pr_ci95_low"] = ci_pr_lo
    df_ab["delta_pr_ci95_high"] = ci_pr_hi

    cols = [
        "variant",
        "accuracy",
        "f1_macro",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "brier_score",
        "delta_roc_auc",
        "delta_auc_ci95_low",
        "delta_auc_ci95_high",
        "delta_pr_auc",
        "delta_pr_ci95_low",
        "delta_pr_ci95_high",
        "delta_f1_macro",
        "train_time_sec",
    ]
    return df_ab[cols]


def run_robustness_experiment(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    C_tfidf: float,
    C_hybrid: float,
) -> tuple[pd.DataFrame, Dict[str, object]]:
    """Run the Recommendation-Language Masking Robustness Experiment."""
    tr_masked_txt, tr_changed = mask_recommendation_language(train_df["full_text"])
    te_masked_txt, te_changed = mask_recommendation_language(test_df["full_text"])

    train_masked = train_df.copy()
    train_masked["full_text"] = tr_masked_txt
    test_masked = test_df.copy()
    test_masked["full_text"] = te_masked_txt

    y_test = test_df["recommended"].to_numpy()
    changed_idx = te_changed.to_numpy()

    rows = []
    # Evaluate both Hybrid and TF-IDF Only (to isolate pure text resilience without airline metadata!)
    for model_label, cls_factory in [
        ("Hybrid (Meta+TFIDF+Lex)", lambda: HybridRecommendationClassifier(max_features=20000, min_df=3, C=C_hybrid)),
        ("TF-IDF + LR (Text Only)", lambda: TfidfTextClassifier(max_features=20000, min_df=3, C=C_tfidf)),
    ]:
        m_orig = cls_factory().fit(train_df)
        m_mask = cls_factory().fit(train_masked)

        for cond_name, model_used, eval_df in [
            ("1. Orig Train -> Orig Test", m_orig, test_df),
            ("2. Orig Train -> Masked Test", m_orig, test_masked),
            ("3. Masked Train -> Masked Test", m_mask, test_masked),
        ]:
            probs = model_used.predict_proba(eval_df)
            met_all = compute_classification_metrics(y_test, probs)
            met_sub = compute_classification_metrics(y_test[changed_idx], probs[changed_idx])
            rows.append(
                {
                    "model": model_label,
                    "condition": cond_name,
                    "n_test": len(eval_df),
                    "n_masked_subset": int(changed_idx.sum()),
                    "roc_auc": met_all["roc_auc"],
                    "pr_auc": met_all["pr_auc"],
                    "accuracy": met_all["accuracy"],
                    "f1_macro": met_all["f1_macro"],
                    "log_loss": met_all["log_loss"],
                    "subset_roc_auc": met_sub["roc_auc"],
                    "subset_pr_auc": met_sub["pr_auc"],
                    "subset_accuracy": met_sub["accuracy"],
                    "subset_f1_macro": met_sub["f1_macro"],
                }
            )

    # Extract top TF-IDF terms before and after masking
    m_txt_orig = TfidfTextClassifier(max_features=20000, min_df=3, C=C_tfidf).fit(train_df)
    m_txt_mask = TfidfTextClassifier(max_features=20000, min_df=3, C=C_tfidf).fit(train_masked)
    pos_o, neg_o = extract_top_text_features(m_txt_orig.vectorizer, m_txt_orig.clf.coef_[0], top_k=12)
    pos_m, neg_m = extract_top_text_features(m_txt_mask.vectorizer, m_txt_mask.clf.coef_[0], top_k=12)

    examples = []
    for idx in test_df[te_changed].sample(min(6, int(te_changed.sum())), random_state=42).index:
        examples.append(
            {
                "recommended": int(test_df.loc[idx, "recommended"]),
                "airline": str(test_df.loc[idx, "airline"]),
                "original_excerpt": str(test_df.loc[idx, "full_text"])[:240],
                "masked_excerpt": str(test_masked.loc[idx, "full_text"])[:240],
            }
        )

    meta = {
        "train_masked_count": int(tr_changed.sum()),
        "train_masked_pct": round(float(tr_changed.mean() * 100.0), 2),
        "test_masked_count": int(te_changed.sum()),
        "test_masked_pct": round(float(te_changed.mean() * 100.0), 2),
        "test_masked_pos_rate": round(float(y_test[changed_idx].mean()), 4),
        "top_pos_orig": pos_o.to_dict(orient="records"),
        "top_neg_orig": neg_o.to_dict(orient="records"),
        "top_pos_masked": pos_m.to_dict(orient="records"),
        "top_neg_masked": neg_m.to_dict(orient="records"),
        "examples": examples,
    }
    return pd.DataFrame(rows), meta


def run_error_analysis(
    test_df: pd.DataFrame,
    probs: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    """Inspect confusion matrix, confidence calibration on errors, themes, and case studies."""
    y_true = test_df["recommended"].to_numpy()
    y_pred = (probs >= 0.5).astype(int)

    work = test_df.copy()
    work["y_true"] = y_true
    work["y_pred"] = y_pred
    work["y_prob"] = probs
    work["confidence"] = np.maximum(probs, 1.0 - probs)
    work["error_type"] = np.where(
        (y_true == 0) & (y_pred == 1),
        "FP",
        np.where((y_true == 1) & (y_pred == 0), "FN", np.where(y_true == 1, "TP", "TN")),
    )

    # Extract domain lexicon presence + hedging/mixed-sentiment indicators
    dom = extract_domain_features(work, "full_text")
    dom_names = get_domain_feature_names("all")
    for idx, col in enumerate(dom_names):
        work[col] = dom[:, idx]
    work["has_mixed_cue"] = work["full_text"].str.contains(
        r"\b(?:however|although|despite|though|except|overall|bit|slightly|but)\b",
        case=False,
        regex=True,
    ).astype(int)

    theme_cols = ["lex_delay_cancel", "lex_baggage", "lex_seat_legroom", "lex_crew_service", "lex_fees_refund"]
    theme_summary = {}
    for et in ["TN", "FP", "FN", "TP"]:
        sub = work[work["error_type"] == et]
        theme_summary[et] = {
            "count": int(len(sub)),
            "mean_prob": round(float(sub["y_prob"].mean()), 4) if len(sub) else None,
            "mean_confidence": round(float(sub["confidence"].mean()), 4) if len(sub) else None,
            "median_words": float(sub["full_text"].str.split().str.len().median()) if len(sub) else None,
            "mixed_cue_rate": round(float(sub["has_mixed_cue"].mean()), 4) if len(sub) else None,
            **{
                f"{c}_rate": round(float((sub[c] > 0).mean()), 4) if len(sub) else None
                for c in theme_cols
            },
        }

    # Select representative high-confidence & borderline FP / FN examples (shortened excerpts)
    fps = work[work["error_type"] == "FP"].sort_values("y_prob", ascending=False)
    fns = work[work["error_type"] == "FN"].sort_values("y_prob", ascending=True)
    selected = pd.concat([fps.head(4), fps.tail(2), fns.head(4), fns.tail(2)])

    ex_rows = []
    for _, r in selected.iterrows():
        ex_rows.append(
            {
                "error_type": r["error_type"],
                "true_label": int(r["y_true"]),
                "pred_label": int(r["y_pred"]),
                "pred_prob": round(float(r["y_prob"]), 4),
                "overall_rating": None if pd.isna(r["overall_rating"]) else float(r["overall_rating"]),
                "airline": str(r["airline"]),
                "cabin_type": str(r["cabin_type"]),
                "traveller_type": str(r["traveller_type"]),
                "excerpt": str(r["full_text"])[:280].replace("\n", " "),
            }
        )

    return theme_summary, pd.DataFrame(ex_rows)


def main() -> None:
    csv_path = find_dataset_csv(ROOT / "dataset")
    if csv_path is None:
        raise FileNotFoundError("Real Airline_review.csv not found.")
    print(f"[Data] Using: {csv_path}")

    raw_df = pd.read_csv(csv_path, low_memory=False)
    df = load_airline_reviews_dataset(csv_path, deduplicate=True, deduplicate_review_text=True)
    print(f"[Data] Raw={len(raw_df):,} -> Deduplicated={len(df):,} | PosRate={df['recommended'].mean():.4f}")

    # 1. Splits
    tr_s, va_s, te_s = make_splits(df, strategy="stratified", seed=42)
    tr_t, va_t, te_t = make_splits(df, strategy="temporal", seed=42)

    # Stripped rating-excluded Task 1 DataFrames (overall_rating and 7 sub-ratings removed)
    tr_s_t1 = select_task1_dataframe(tr_s, include_target=True)
    va_s_t1 = select_task1_dataframe(va_s, include_target=True)
    te_s_t1 = select_task1_dataframe(te_s, include_target=True)
    tr_t_t1 = select_task1_dataframe(tr_t, include_target=True)
    va_t_t1 = select_task1_dataframe(va_t, include_target=True)
    te_t_t1 = select_task1_dataframe(te_t, include_target=True)

    # Verify zero review_text overlap
    assert len(set(tr_s_t1["review_text"]) & set(te_s_t1["review_text"])) == 0
    assert len(set(tr_s_t1["review_text"]) & set(va_s_t1["review_text"])) == 0
    assert len(set(tr_t_t1["review_text"]) & set(te_t_t1["review_text"])) == 0

    # 2. Tune on val_df
    print("[Tune] Tuning hyperparameters on stratified validation split...")
    tune_s = tune_on_validation(tr_s, va_s, tr_s_t1, va_s_t1)
    print("[Tune] Tuning hyperparameters on temporal validation split...")
    tune_t = tune_on_validation(tr_t, va_t, tr_t_t1, va_t_t1)

    # 3. Main Model Suites (strictly on stripped Task 1 DataFrames)
    strat_df, strat_models, strat_val_probs, strat_test_probs = evaluate_suite(
        tr_s_t1, va_s_t1, te_s_t1, tune_s, "stratified"
    )
    temp_df, temp_models, temp_val_probs, temp_test_probs = evaluate_suite(
        tr_t_t1, va_t_t1, te_t_t1, tune_t, "temporal"
    )

    strat_df.to_csv(MODELS_DIR / "stratified_classification_metrics.csv", index=False)
    temp_df.to_csv(MODELS_DIR / "temporal_classification_metrics.csv", index=False)

    # Regression (overall_rating)
    reg_rows = []
    for sname, tr_x, te_x, tune_x in [
        ("stratified", tr_s, te_s, tune_s),
        ("temporal", tr_t, te_t, tune_t),
    ]:
        tr_valid = tr_x.dropna(subset=["overall_rating"])
        te_valid = te_x.dropna(subset=["overall_rating"])
        mean_pred = np.full(len(te_valid), float(tr_valid["overall_rating"].mean()))
        mean_met = compute_regression_metrics(te_valid["overall_rating"].to_numpy(), mean_pred)
        mean_met.update({"split": sname, "model": "Mean Rating Baseline", "n_test": len(te_valid)})
        reg_rows.append(mean_met)

        reg_m = TfidfRatingRegressor(
            max_features=20000, min_df=3, alpha=tune_x["TF-IDF + Ridge (Rating)"]["alpha"]
        ).fit(tr_x)
        r_met = compute_regression_metrics(te_valid["overall_rating"].to_numpy(), reg_m.predict(te_valid))
        r_met.update({"split": sname, "model": "TF-IDF + Ridge", "n_test": len(te_valid)})
        reg_rows.append(r_met)
    reg_df = pd.DataFrame(reg_rows)[["split", "model", "n_test", "rmse", "mae", "r2"]]
    reg_df.to_csv(MODELS_DIR / "regression_metrics.csv", index=False)

    # Plots for comparison & temporal generalization
    plt.close(plot_model_comparison(strat_df, metric="roc_auc", save_path=FIG_DIR / "model_comparison_roc_auc.png"))
    plt.close(plot_roc_curves(te_s["recommended"].to_numpy(), strat_test_probs, save_path=FIG_DIR / "roc_curves.png"))
    plt.close(
        plot_temporal_generalization(
            strat_df,
            temp_df,
            save_path=FIG_DIR / "temporal_vs_stratified.png",
            strat_pos_pct=float(te_s["recommended"].mean() * 100.0),
            temp_pos_pct=float(te_t["recommended"].mean() * 100.0),
        )
    )

    # 4. Feature Ablation Study (Stratified + Temporal check, on stripped Task 1 DataFrames)
    print("[Ablation] Running feature-group ablation with 1,000-sample paired bootstrap CIs...")
    ablation_df = run_ablation(tr_s_t1, te_s_t1, C_val=tune_s["Hybrid (Meta+TFIDF+Lex)"]["C"])
    ablation_df.to_csv(MODELS_DIR / "ablation_results.csv", index=False)
    plt.close(plot_ablation_results(ablation_df, save_path=FIG_DIR / "ablation_study.png"))

    ablation_temp_df = run_ablation(tr_t_t1, te_t_t1, C_val=tune_t["Hybrid (Meta+TFIDF+Lex)"]["C"])
    ablation_temp_df.to_csv(MODELS_DIR / "temporal_ablation_results.csv", index=False)

    # 5. Calibration Analysis (Stratified & Temporal)
    print("[Calibration] Evaluating uncalibrated vs. validation-fitted Platt & Isotonic calibration...")
    cal_rows = []
    for sname, va_x, te_x, vprobs_map, tprobs_map in [
        ("stratified", va_s, te_s, strat_val_probs, strat_test_probs),
        ("temporal", va_t, te_t, temp_val_probs, temp_test_probs),
    ]:
        y_va = va_x["recommended"].to_numpy()
        y_te = te_x["recommended"].to_numpy()
        for mname in ["Metadata Bias (LR)", "Airline-Segment LF", "TF-IDF + LR", "Hybrid (Meta+TFIDF+Lex)"]:
            vp = vprobs_map[mname]
            tp = tprobs_map[mname]
            platt = fit_platt_calibrator(vp, y_va)
            iso = fit_isotonic_calibrator(vp, y_va)
            tp_platt = platt(tp)
            tp_iso = iso(tp)
            for cal_method, p_eval in [("Uncalibrated", tp), ("Validation Platt", tp_platt), ("Validation Isotonic", tp_iso)]:
                met = compute_classification_metrics(y_te, p_eval)
                met.update({"split": sname, "model": mname, "calibration": cal_method})
                cal_rows.append(met)
    cal_df = pd.DataFrame(cal_rows)[
        ["split", "model", "calibration", "roc_auc", "accuracy", "f1_macro", "log_loss", "brier_score", "ece"]
    ]
    cal_df.to_csv(MODELS_DIR / "calibration_results.csv", index=False)

    hyb_platt = fit_platt_calibrator(
        strat_val_probs["Hybrid (Meta+TFIDF+Lex)"], va_s["recommended"].to_numpy()
    )(strat_test_probs["Hybrid (Meta+TFIDF+Lex)"])
    hyb_iso = fit_isotonic_calibrator(
        strat_val_probs["Hybrid (Meta+TFIDF+Lex)"], va_s["recommended"].to_numpy()
    )(strat_test_probs["Hybrid (Meta+TFIDF+Lex)"])
    plt.close(
        plot_confusion_and_calibration(
            te_s["recommended"].to_numpy(),
            strat_test_probs["Hybrid (Meta+TFIDF+Lex)"],
            hyb_platt,
            model_name="Hybrid Model",
            cal_label="Validation Platt",
            probs_cal2=hyb_iso,
            cal_label2="Validation Isotonic",
            save_path=FIG_DIR / "confusion_and_calibration.png",
        )
    )

    # 6. Error Analysis
    print("[Errors] Running confusion-matrix and error theme analysis...")
    err_themes, err_examples = run_error_analysis(te_s, strat_test_probs["Hybrid (Meta+TFIDF+Lex)"])
    err_examples.to_csv(MODELS_DIR / "error_analysis_examples.csv", index=False)

    # 7. Subgroup Reliability (with comparison against Airline Rate baseline!)
    print("[Subgroups] Evaluating subgroup reliability...")
    te_sub = te_s.copy()
    te_sub["period"] = pd.cut(
        te_sub["year"], bins=[2000, 2015, 2019, 2025], labels=["2002–2015", "2016–2019", "2020–2023"]
    ).astype(str)
    train_counts = tr_s["airline"].value_counts()
    te_sub["airline_tier"] = te_sub["airline"].map(
        lambda a: "High-Vol (>=50 train)"
        if train_counts.get(a, 0) >= 50
        else ("Mid-Vol (10–49 train)" if train_counts.get(a, 0) >= 10 else "Long-Tail (<10 train)")
    )
    te_sub["subrating_completeness"] = np.where(
        te_sub[SUBRATING_COLS].notna().sum(axis=1) >= 6,
        "Rich Sub-Ratings (>=6 of 7)",
        "Sparse Sub-Ratings (<6 of 7)",
    )

    subgroup_frames = []
    hyb_probs_s = strat_test_probs["Hybrid (Meta+TFIDF+Lex)"]
    base_probs_s = strat_test_probs["Airline Rate"]
    for grp_col in ["cabin_type", "traveller_type", "verified", "period", "airline_tier", "subrating_completeness"]:
        df_h = evaluate_by_segment(te_sub, hyb_probs_s, segment_col=grp_col, min_count=20)
        df_h["model"] = "Hybrid (Meta+TFIDF+Lex)"
        df_h = df_h.rename(columns={grp_col: "subgroup_value"})
        df_h["subgroup_type"] = grp_col

        df_b = evaluate_by_segment(te_sub, base_probs_s, segment_col=grp_col, min_count=20)
        df_b["model"] = "Airline Rate Baseline"
        df_b = df_b.rename(columns={grp_col: "subgroup_value"})
        df_b["subgroup_type"] = grp_col

        subgroup_frames.extend([df_h, df_b])

        if grp_col == "traveller_type":
            plt.close(
                plot_subgroup_reliability(
                    df_h.rename(columns={"subgroup_value": grp_col}),
                    grp_col,
                    title="Hybrid Model Subgroup Reliability by Traveller Type",
                    save_path=FIG_DIR / "subgroup_traveller_reliability.png",
                )
            )
        if grp_col == "cabin_type":
            plt.close(
                plot_subgroup_reliability(
                    df_h.rename(columns={"subgroup_value": grp_col}),
                    grp_col,
                    title="Hybrid Model Subgroup Reliability by Cabin Type",
                    save_path=FIG_DIR / "subgroup_cabin_reliability.png",
                )
            )

    sub_all_df = pd.concat(subgroup_frames, ignore_index=True)
    sub_all_df.to_csv(MODELS_DIR / "subgroup_results.csv", index=False)

    # 8. Creative Contribution: Recommendation-Language Masking (on stripped Task 1 DataFrames)
    print("[Robustness] Running Recommendation-Language Masking Experiment...")
    rob_df, rob_meta = run_robustness_experiment(
        tr_s_t1,
        te_s_t1,
        C_tfidf=tune_s["TF-IDF + LR"]["C"],
        C_hybrid=tune_s["Hybrid (Meta+TFIDF+Lex)"]["C"],
    )
    rob_df.to_csv(MODELS_DIR / "robustness_masking_results.csv", index=False)
    plt.close(
        plot_robustness_masking(
            rob_df[rob_df["model"] == "TF-IDF + LR (Text Only)"].copy(),
            save_path=FIG_DIR / "robustness_masking.png",
        )
    )

    # 9. Task 2 Sub-Rating Drivers (Train-fitted + Full-data comparison + Bivariate)
    print("[Task2] Running sub-rating driver and bivariate correlation analysis...")
    drv_cabin_tr = analyze_subrating_drivers(tr_s, group_col="cabin_type", min_group_size=30, include_missing_indicators=True)
    drv_cabin_all = analyze_subrating_drivers(df, group_col="cabin_type", min_group_size=30, include_missing_indicators=True)
    biv_cabin_all = analyze_subrating_bivariate(df, group_col="cabin_type", min_group_size=30)
    drv_trav_all = analyze_subrating_drivers(df, group_col="traveller_type", min_group_size=30, include_missing_indicators=True)
    biv_trav_all = analyze_subrating_bivariate(df, group_col="traveller_type", min_group_size=30)

    drv_cabin_tr.to_csv(MODELS_DIR / "subrating_drivers_cabin_train.csv", index=False)
    drv_cabin_all.to_csv(MODELS_DIR / "subrating_drivers_cabin_all.csv", index=False)
    biv_cabin_all.to_csv(MODELS_DIR / "subrating_bivariate_cabin.csv", index=False)
    drv_trav_all.to_csv(MODELS_DIR / "subrating_drivers_traveller_all.csv", index=False)
    biv_trav_all.to_csv(MODELS_DIR / "subrating_bivariate_traveller.csv", index=False)

    plt.close(
        plot_subrating_drivers(
            drv_cabin_all,
            save_path=FIG_DIR / "subrating_drivers_by_cabin.png",
            title="Sub-Rating Drivers of Airline Recommendation by Cabin Type",
        )
    )
    plt.close(
        plot_subrating_drivers(
            drv_trav_all,
            save_path=FIG_DIR / "subrating_drivers_by_traveller.png",
            title="Sub-Rating Drivers of Airline Recommendation by Traveller Type",
        )
    )

    # Disagreement cases: high sub-ratings (>=4.0) yet not recommended, vs. low (<=2.0) yet recommended
    sub_mean = df[SUBRATING_COLS].mean(axis=1)
    n_rated = df[SUBRATING_COLS].notna().sum(axis=1)
    high_not_rec = df[(n_rated >= 3) & (sub_mean >= 4.0) & (df["recommended"] == 0)]
    low_rec = df[(n_rated >= 3) & (sub_mean <= 2.0) & (df["recommended"] == 1)]
    disagreement_summary = {
        "high_subrating_not_rec_count": int(len(high_not_rec)),
        "low_subrating_rec_count": int(len(low_rec)),
        "high_not_rec_delay_rate": round(
            float(high_not_rec["full_text"].str.contains(r"\b(?:delay|delayed|cancel|cancelled|refund|luggage|baggage)\b", case=False, regex=True).mean()),
            4,
        ) if len(high_not_rec) else None,
        "overall_delay_rate": round(
            float(df["full_text"].str.contains(r"\b(?:delay|delayed|cancel|cancelled|refund|luggage|baggage)\b", case=False, regex=True).mean()),
            4,
        ),
    }

    # Additional audit diagnostics: unseen carriers, boundary days, and temporal TF-IDF vs Hybrid CI
    unseen_airlines_temp = sorted(set(te_t["airline"]) - set(tr_t["airline"]))
    unseen_rows_temp = int(te_t["airline"].isin(unseen_airlines_temp).sum())
    b1 = tr_t["date_parsed"].max()
    b2 = va_t["date_parsed"].max()
    temp_ci_auc = paired_bootstrap_ci(
        te_t["recommended"].to_numpy(),
        temp_test_probs["TF-IDF + LR"],
        temp_test_probs["Hybrid (Meta+TFIDF+Lex)"],
        roc_auc_score,
        n_boot=1000,
        seed=42,
    )
    temp_ci_pr = paired_bootstrap_ci(
        te_t["recommended"].to_numpy(),
        temp_test_probs["TF-IDF + LR"],
        temp_test_probs["Hybrid (Meta+TFIDF+Lex)"],
        average_precision_score,
        n_boot=1000,
        seed=42,
    )

    # Save structured summary JSON
    summary = {
        "dataset": {
            "raw_rows": int(len(raw_df)),
            "dedup_rows": int(len(df)),
            "pos_rate": round(float(df["recommended"].mean()), 4),
            "date_min": str(df["date_parsed"].min().date()),
            "date_max": str(df["date_parsed"].max().date()),
            "date_flown_missing": int(raw_df["Date Flown"].isna().sum()),
            "review_date_missing": int(raw_df["Review Date"].isna().sum()),
        },
        "splits": {
            "stratified": {
                "n_train": len(tr_s),
                "n_val": len(va_s),
                "n_test": len(te_s),
                "pos_train": round(float(tr_s["recommended"].mean()), 4),
                "pos_val": round(float(va_s["recommended"].mean()), 4),
                "pos_test": round(float(te_s["recommended"].mean()), 4),
            },
            "temporal": {
                "n_train": len(tr_t),
                "n_val": len(va_t),
                "n_test": len(te_t),
                "pos_train": round(float(tr_t["recommended"].mean()), 4),
                "pos_val": round(float(va_t["recommended"].mean()), 4),
                "pos_test": round(float(te_t["recommended"].mean()), 4),
                "range_train": [str(tr_t["date_parsed"].min().date()), str(tr_t["date_parsed"].max().date())],
                "range_val": [str(va_t["date_parsed"].min().date()), str(va_t["date_parsed"].max().date())],
                "range_test": [str(te_t["date_parsed"].min().date()), str(te_t["date_parsed"].max().date())],
                "boundary_dates": {
                    str(b1.date()): {"train_rows": int((tr_t["date_parsed"] == b1).sum()), "val_rows": int((va_t["date_parsed"] == b1).sum())},
                    str(b2.date()): {"val_rows": int((va_t["date_parsed"] == b2).sum()), "test_rows": int((te_t["date_parsed"] == b2).sum())},
                },
                "unseen_airlines_in_test": len(unseen_airlines_temp),
                "unseen_airline_test_rows": unseen_rows_temp,
                "tfidf_vs_hybrid_roc_auc_ci95": [round(temp_ci_auc["ci_low"], 4), round(temp_ci_auc["ci_high"], 4)],
                "tfidf_vs_hybrid_pr_auc_ci95": [round(temp_ci_pr["ci_low"], 4), round(temp_ci_pr["ci_high"], 4)],
            },
        },
        "validation_tuning": {"stratified": tune_s, "temporal": tune_t},
        "error_analysis_themes": err_themes,
        "robustness_masking": rob_meta,
        "subrating_disagreement": disagreement_summary,
    }
    (MODELS_DIR / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stratified Classification (Test) ===")
    print(strat_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Temporal Classification (Test) ===")
    print(temp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Ablation Study (Stratified Test) ===")
    print(ablation_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Robustness Masking ===")
    print(rob_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n[OK] All experiments completed and saved to models/ and figures/.")


if __name__ == "__main__":
    main()

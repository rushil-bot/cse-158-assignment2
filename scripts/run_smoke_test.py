"""End-to-end smoke test for the Airline Reviews Assignment 2 pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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
    assert_no_task1_leakage,
    find_dataset_csv,
    load_airline_reviews_dataset,
    make_splits,
    make_synthetic_airline_reviews,
    select_task1_dataframe,
)
from src.evaluate import (  # noqa: E402
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_by_segment,
    extract_top_text_features,
    plot_model_comparison,
    plot_roc_curves,
    plot_subrating_drivers,
)
from src.models import (  # noqa: E402
    AirlineSegmentLatentFactor,
    HybridRecommendationClassifier,
    analyze_subrating_drivers,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Airline Reviews Assignment 2 pipeline smoke test.")
    parser.add_argument("--strategy", choices=["stratified", "temporal"], default="stratified")
    parser.add_argument("--save-plots", action="store_true", help="Save PNG figures to figures/.")
    args = parser.parse_args()

    dataset_dir = ROOT / "dataset"
    csv_path = find_dataset_csv(dataset_dir)
    if csv_path is not None:
        print(f"[Data] Found real dataset: {csv_path}")
        df = load_airline_reviews_dataset(csv_path)
    else:
        print("[Data] No CSV found in dataset/. Using synthetic airline reviews for smoke test.")
        df = make_synthetic_airline_reviews(n_samples=1200, seed=42)

    print(f"[Data] Rows: {len(df)} | Positive rate (recommended=1): {df['recommended'].mean():.3f}")
    train_df, val_df, test_df = make_splits(df, strategy=args.strategy)
    print(f"[Split:{args.strategy}] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Strip post-hoc numeric ratings before passing splits into Task 1 classifiers
    train_t1 = select_task1_dataframe(train_df, include_target=True)
    test_t1 = select_task1_dataframe(test_df, include_target=True)
    assert_no_task1_leakage(train_t1.columns, allow_target=True)
    assert_no_task1_leakage(test_t1.columns, allow_target=True)

    models = {
        "Majority": MajorityBaseline(),
        "Airline Rate": AirlineRateBaseline(smoothing=10.0),
        "Metadata Bias (LR)": MetadataBiasClassifier(C=1.0),
        "Airline-Segment LF": AirlineSegmentLatentFactor(n_factors=6, n_epochs=20),
        "TF-IDF + LR": TfidfTextClassifier(max_features=10000, min_df=2, C=2.0),
        "Hybrid (Meta+TFIDF+Lex)": HybridRecommendationClassifier(max_features=10000, min_df=2, C=2.0),
    }

    y_test = test_t1["recommended"].to_numpy()
    rows = []
    probs_map = {}

    for name, model in models.items():
        model.fit(train_t1)
        probs = model.predict_proba(test_t1)
        probs_map[name] = probs
        metrics = compute_classification_metrics(y_test, probs)
        metrics["model"] = name
        rows.append(metrics)

    results_df = pd.DataFrame(rows)[["model", "roc_auc", "pr_auc", "accuracy", "f1_macro", "log_loss"]]
    print("\n=== Task 1: Rating-Excluded Recommendation Prediction (Test Set) ===")
    print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if "overall_rating" in train_df.columns and train_df["overall_rating"].notna().sum() > 50:
        reg = TfidfRatingRegressor(max_features=10000, min_df=2)
        reg.fit(train_df)
        valid_test = test_df.dropna(subset=["overall_rating"])
        preds = reg.predict(valid_test)
        reg_metrics = compute_regression_metrics(valid_test["overall_rating"].to_numpy(), preds)
        print("\n=== Overall Rating Regression (TF-IDF + Ridge) ===")
        print({k: round(v, 4) for k, v in reg_metrics.items()})

    print("\n=== Segment Validity Check (Hybrid Model by cabin_type) ===")
    seg_df = evaluate_by_segment(test_t1, probs_map["Hybrid (Meta+TFIDF+Lex)"], segment_col="cabin_type", min_count=10)
    print(seg_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    tfidf_model = models["TF-IDF + LR"]
    pos_df, neg_df = extract_top_text_features(tfidf_model.vectorizer, tfidf_model.clf.coef_[0], top_k=5)
    print("\n=== Top Positive N-grams (TF-IDF) ===")
    print(pos_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Top Negative N-grams (TF-IDF) ===")
    print(neg_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    drivers_df = analyze_subrating_drivers(df, group_col="cabin_type", min_group_size=30)
    if not drivers_df.empty:
        print("\n=== Task 2: Sub-Rating Drivers by Cabin Type ===")
        print(drivers_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    figures_dir = ROOT / "figures"
    fig1 = plot_model_comparison(
        results_df,
        metric="roc_auc",
        save_path=(figures_dir / "model_comparison_roc_auc.png") if args.save_plots else None,
    )
    fig2 = plot_roc_curves(
        y_test,
        probs_map,
        save_path=(figures_dir / "roc_curves.png") if args.save_plots else None,
    )
    if not drivers_df.empty:
        fig3 = plot_subrating_drivers(
            drivers_df,
            save_path=(figures_dir / "subrating_drivers_by_cabin.png") if args.save_plots else None,
        )
        plt.close(fig3)
    plt.close(fig1)
    plt.close(fig2)

    print("\n[OK] Smoke test completed cleanly.")


if __name__ == "__main__":
    main()

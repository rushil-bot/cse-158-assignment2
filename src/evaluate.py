"""Evaluation metrics, subgroup diagnostics, text feature inspection, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

# Colorblind-friendly Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "grey": "#666666",
}


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE) using `n_bins` equal-width bins over [0, 1].
    Each non-empty bin contributes (|B_m| / N) * |acc(B_m) - conf(B_m)|.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def calibration_bin_stats(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return per-bin mean predicted probability, empirical positive rate, and counts."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        rows.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]" if i == n_bins - 1 else f"[{lo:.1f}, {hi:.1f})",
                "count": cnt,
                "mean_prob": float(np.mean(y_prob[mask])) if cnt > 0 else np.nan,
                "frac_pos": float(np.mean(y_true[mask])) if cnt > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def fit_platt_calibrator(val_probs: np.ndarray, val_y: np.ndarray):
    """Fit Platt scaling (logistic regression on log-odds) strictly on validation outputs."""
    p = np.clip(np.asarray(val_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(logits, np.asarray(val_y, dtype=int))

    def _transform(probs: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        q_logits = np.log(q / (1.0 - q)).reshape(-1, 1)
        return lr.predict_proba(q_logits)[:, 1]

    return _transform


def fit_isotonic_calibrator(val_probs: np.ndarray, val_y: np.ndarray):
    """Fit isotonic regression calibration strictly on validation outputs."""
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.clip(np.asarray(val_probs, dtype=float), 0.0, 1.0), np.asarray(val_y, dtype=float))

    def _transform(probs: np.ndarray) -> np.ndarray:
        return np.clip(iso.transform(np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)), 1e-6, 1.0 - 1e-6)

    return _transform


def paired_bootstrap_ci(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute review-level paired bootstrap 95% confidence interval for
    (metric(probs_a) - metric(probs_b)) on identical held-out observations.

    Assumes independent review observations and does not account for
    within-airline clustering.
    """
    y_true = np.asarray(y_true)
    probs_a = np.asarray(probs_a)
    probs_b = np.asarray(probs_b)
    n = len(y_true)
    obs_diff = float(metric_fn(y_true, probs_a) - metric_fn(y_true, probs_b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            diffs[b] = obs_diff
            continue
        diffs[b] = float(metric_fn(y_b, probs_a[idx]) - metric_fn(y_b, probs_b[idx]))

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": obs_diff,
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "std": float(np.std(diffs)),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute comprehensive binary classification, ranking, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob_clip = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob_clip >= threshold).astype(int)

    has_two_classes = len(np.unique(y_true)) >= 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_two_classes else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_clip)) if has_two_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob_clip)) if has_two_classes else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob_clip, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, y_prob_clip)),
        "ece": float(compute_ece(y_true, y_prob_clip, n_bins=n_bins)),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression metrics for overall_rating prediction."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_by_segment(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    segment_col: str = "cabin_type",
    target_col: str = "recommended",
    min_count: int = 20,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Slice classification performance across a categorical column (validity check)."""
    work = df[[segment_col, target_col]].copy()
    work["y_prob"] = y_prob

    rows = []
    for seg_val, sub in work.groupby(segment_col):
        if len(sub) < min_count:
            continue
        metrics = compute_classification_metrics(
            sub[target_col].to_numpy(), sub["y_prob"].to_numpy(), threshold=threshold
        )
        metrics[segment_col] = str(seg_val)
        metrics["n_samples"] = len(sub)
        metrics["pos_rate"] = float(sub[target_col].mean())
        rows.append(metrics)

    cols = [
        segment_col,
        "n_samples",
        "pos_rate",
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_macro",
        "log_loss",
        "brier_score",
    ]
    return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)


def extract_top_text_features(
    vectorizer,
    coef: np.ndarray,
    offset: int = 0,
    top_k: int = 15,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return top positive and negative n-grams from a fitted linear text model."""
    vocab = vectorizer.get_feature_names_out()
    weights = coef[offset : offset + len(vocab)]
    order = np.argsort(weights)

    neg_idx = order[:top_k]
    pos_idx = order[-top_k:][::-1]

    pos_df = pd.DataFrame({"term": vocab[pos_idx], "weight": weights[pos_idx]})
    neg_df = pd.DataFrame({"term": vocab[neg_idx], "weight": weights[neg_idx]})
    return pos_df, neg_df


def plot_model_comparison(
    results_df: pd.DataFrame,
    metric: str = "roc_auc",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Horizontal bar chart comparing models on a chosen metric."""
    sorted_df = results_df.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(sorted_df["model"], sorted_df[metric], color="#2b6cb0")
    ax.set_xlabel(metric.upper())
    ax.set_title(f"Model Comparison ({metric.upper()})")
    ax.set_xlim(0, min(1.10, float(sorted_df[metric].max()) * 1.14))
    for bar, val in zip(bars, sorted_df[metric]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_roc_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot overlaid ROC curves for multiple models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Rating-Excluded Recommendation Prediction")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_subrating_drivers(
    drivers_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Sub-Rating Drivers of Airline Recommendation by Segment",
) -> plt.Figure:
    """Grouped bar chart of standardized sub-rating coefficients across segments."""
    feature_cols = [c for c in drivers_df.columns if c not in ("segment", "n_samples")]
    n_seg = len(drivers_df)
    x = np.arange(len(feature_cols))
    width = 0.8 / max(1, n_seg)

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, (_, row) in enumerate(drivers_df.iterrows()):
        vals = [row[c] for c in feature_cols]
        offset = (idx - (n_seg - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=f"{row['segment']} (n={int(row['n_samples']):,})")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in feature_cols], rotation=20, ha="right")
    ax.set_ylabel("Standardized Log-Odds Coefficient")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _save_fig_if_requested(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_eda_airlines(
    df: pd.DataFrame,
    min_reviews: int = 30,
    top_k: int = 15,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot top-k and bottom-k airlines by recommendation rate (filtered by min_reviews)."""
    stats = df.groupby("airline")["recommended"].agg(["count", "mean"])
    eligible = stats[stats["count"] >= min_reviews].sort_values("mean", ascending=False)
    if eligible.empty:
        eligible = stats.sort_values("mean", ascending=False)

    top_df = eligible.head(top_k).copy()
    bot_df = eligible.tail(top_k).copy()
    combined = pd.concat([top_df, bot_df]).drop_duplicates()
    combined = combined.sort_values("mean", ascending=True)

    colors = ["#c53030" if m < float(df["recommended"].mean()) else "#2b6cb0" for m in combined["mean"]]
    fig, ax = plt.subplots(figsize=(9.5, max(5.5, 0.28 * len(combined))))
    bars = ax.barh(combined.index, combined["mean"], color=colors)
    ax.axvline(float(df["recommended"].mean()), color="black", linestyle="--", linewidth=1, label="Global Mean")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Recommendation Rate")
    ax.set_title(f"Top & Bottom Airlines by Recommendation Rate (n >= {min_reviews} reviews)")
    for bar, (_, row) in zip(bars, combined.iterrows()):
        ax.text(
            row["mean"] + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean']:.2f} (n={int(row['count'])})",
            va="center",
            fontsize=8,
        )
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_eda_segments(
    df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot recommendation rate and volume across cabin_type, traveller_type, and verified."""
    cols = [("cabin_type", "Cabin Type"), ("traveller_type", "Traveller Type"), ("verified", "Verification Status")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    global_mean = float(df["recommended"].mean())

    for ax, (col, title) in zip(axes, cols):
        seg = df.groupby(col)["recommended"].agg(["count", "mean"]).sort_values("mean", ascending=True)
        bars = ax.barh(seg.index.astype(str), seg["mean"], color="#3182ce")
        ax.axvline(global_mean, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0, 0.85)
        ax.set_xlabel("Recommended Rate")
        ax.set_title(title)
        for bar, (_, row) in zip(bars, seg.iterrows()):
            ax.text(
                row["mean"] + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{row['mean']:.1%} (n={int(row['count']):,})",
                va="center",
                fontsize=8.5,
            )
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Recommendation Rate Across Flight Context Segments", fontsize=13, y=1.02)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_eda_missingness_and_ratings(
    df: pd.DataFrame,
    subrating_cols: List[str],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot sub-rating missingness by period and the bimodal Overall_Rating distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    available = [c for c in subrating_cols if c in df.columns]
    if "year" in df.columns and df["year"].notna().any():
        periods = pd.cut(df["year"], bins=[2000, 2015, 2019, 2025], labels=["2002–2015", "2016–2019", "2020–2023"])
        miss_df = df.assign(_period=periods).groupby("_period", observed=False)[available].apply(
            lambda g: g.isna().mean() * 100.0
        )
        x = np.arange(len(available))
        width = 0.25
        for idx, (label, row) in enumerate(miss_df.iterrows()):
            ax1.bar(x + (idx - 1) * width, row.to_numpy(), width=width, label=str(label))
        ax1.set_xticks(x)
        ax1.set_xticklabels([c.replace("_", " ").title() for c in available], rotation=28, ha="right")
        ax1.set_ylabel("Missingness (%)")
        ax1.set_title("Sub-Rating Missingness by Review Era")
        ax1.legend(title="Period")
        ax1.grid(axis="y", alpha=0.25)

    if "overall_rating" in df.columns:
        n_missing = int(df["overall_rating"].isna().sum())
        valid = df.dropna(subset=["overall_rating"]).copy()
        valid["overall_int"] = valid["overall_rating"].round().astype(int)
        counts = valid.groupby(["overall_int", "recommended"]).size().unstack(fill_value=0)
        ratings = counts.index.to_numpy()
        neg_counts = counts[0].to_numpy() if 0 in counts.columns else np.zeros_like(ratings)
        pos_counts = counts[1].to_numpy() if 1 in counts.columns else np.zeros_like(ratings)
        ax2.bar(ratings, neg_counts, color="#e53e3e", alpha=0.85, label="Not Recommended (0)")
        ax2.bar(ratings, pos_counts, bottom=neg_counts, color="#38a169", alpha=0.85, label="Recommended (1)")
        ax2.set_xticks(ratings)
        ax2.set_xlabel("Overall Rating (1–9)")
        ax2.set_ylabel("Review Count")
        ax2.set_title(f"Bimodal Overall Rating Distribution ({n_missing:,} Missing Excluded)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_eda_temporal_and_length(
    df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 2015–2023 volume/rate drift and review word-length distribution by recommended."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    if "year" in df.columns and df["year"].notna().any():
        yearly = df[df["year"] >= 2015].groupby("year")["recommended"].agg(["count", "mean"])
        years = yearly.index.astype(int).to_numpy()
        ax1.bar(years, yearly["count"], color="#cbd5e0", label="Review Count")
        ax1.set_xlabel("Review Year")
        ax1.set_ylabel("Review Count", color="#4a5568")
        ax1.set_title("Temporal Drift: Review Volume & Recommendation Rate (2015–2023)")

        ax1_twin = ax1.twinx()
        ax1_twin.plot(years, yearly["mean"] * 100.0, color="#2b6cb0", marker="o", linewidth=2.2, label="Recommended %")
        ax1_twin.set_ylabel("Recommended (%)", color="#2b6cb0")
        ax1_twin.set_ylim(0, 70)
        ax1.grid(axis="y", alpha=0.2)

    words = df["full_text"].fillna("").str.split().str.len()
    bins = np.linspace(0, min(500, int(words.quantile(0.99)) + 10), 35)
    ax2.hist(words[df["recommended"] == 0], bins=bins, density=True, alpha=0.55, color="#e53e3e", label="Not Recommended (0)")
    ax2.hist(words[df["recommended"] == 1], bins=bins, density=True, alpha=0.55, color="#38a169", label="Recommended (1)")
    ax2.set_xlabel("Review Word Count (Title + Body)")
    ax2.set_ylabel("Density")
    ax2.set_title("Review Length Distribution by Recommendation")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_temporal_generalization(
    strat_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    strat_pos_pct: Optional[float] = None,
    temp_pos_pct: Optional[float] = None,
) -> plt.Figure:
    """Side-by-side comparison of ROC-AUC and PR-AUC under Stratified vs. Temporal splits."""
    merged = strat_df[["model", "roc_auc", "pr_auc"]].merge(
        temp_df[["model", "roc_auc", "pr_auc"]],
        on="model",
        suffixes=("_strat", "_temp"),
    )
    merged = merged.sort_values("roc_auc_strat", ascending=True)
    y = np.arange(len(merged))
    h = 0.36

    if strat_pos_pct is None:
        maj_s = strat_df.loc[strat_df["model"] == "Majority", "pr_auc"]
        strat_pos_pct = float(maj_s.iloc[0] * 100.0) if len(maj_s) else 33.8
    if temp_pos_pct is None:
        maj_t = temp_df.loc[temp_df["model"] == "Majority", "pr_auc"]
        temp_pos_pct = float(maj_t.iloc[0] * 100.0) if len(maj_t) else 23.8

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), sharey=True)
    for ax, col_s, col_t, title in [
        (ax1, "roc_auc_strat", "roc_auc_temp", "ROC-AUC: Stratified vs. Temporal"),
        (ax2, "pr_auc_strat", "pr_auc_temp", "PR-AUC (Avg Precision): Stratified vs. Temporal"),
    ]:
        b1 = ax.barh(y + h / 2, merged[col_s], height=h, color=PALETTE["blue"], label=f"Stratified Split ({strat_pos_pct:.1f}% pos)")
        b2 = ax.barh(y - h / 2, merged[col_t], height=h, color=PALETTE["vermilion"], label=f"Temporal Split ({temp_pos_pct:.1f}% pos)")
        ax.set_xlim(0, 1.12)
        ax.set_xlabel(title.split(":")[0])
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        for bar in b1:
            v = bar.get_width()
            ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
        for bar in b2:
            v = bar.get_width()
            ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)

    ax1.set_yticks(y)
    ax1.set_yticklabels(merged["model"])
    ax2.legend(loc="lower right")
    fig.suptitle("Random Stratified vs. Chronological Future Generalization", fontsize=13, y=1.01)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_ablation_results(
    ablation_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Publication-style ablation chart showing ROC-AUC, Macro-F1, and delta vs. Full Hybrid."""
    df_plot = ablation_df.sort_values("roc_auc", ascending=True).copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5), sharey=True)

    y = np.arange(len(df_plot))
    colors = [
        PALETTE["green"] if "Full Hybrid" in v else (PALETTE["vermilion"] if "Without" in v else PALETTE["blue"])
        for v in df_plot["variant"]
    ]
    b1 = ax1.barh(y, df_plot["roc_auc"], color=colors, height=0.62)
    ax1.set_xlim(0.45, 1.06)
    ax1.set_xlabel("ROC-AUC")
    ax1.set_title("Ablation Performance (ROC-AUC)")
    ax1.grid(axis="x", alpha=0.25)
    for bar, v in zip(b1, df_plot["roc_auc"]):
        ax1.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    b2 = ax2.barh(y, df_plot["delta_roc_auc"], color=colors, height=0.62)
    ax2.axvline(0.0, color="black", linewidth=1)
    min_d = min(-0.02, float(df_plot["delta_roc_auc"].min()) * 1.25)
    ax2.set_xlim(min_d, 0.04)
    ax2.set_xlabel("ROC-AUC Change vs. Full Hybrid")
    ax2.set_title("Marginal Contribution (Delta ROC-AUC)")
    ax2.grid(axis="x", alpha=0.25)
    for bar, v in zip(b2, df_plot["delta_roc_auc"]):
        xpos = v - 0.004 if v < 0 else v + 0.003
        ha = "right" if v < 0 else "left"
        ax2.text(xpos, bar.get_y() + bar.get_height() / 2, f"{v:+.4f}", va="center", ha=ha, fontsize=8.5)

    ax1.set_yticks(y)
    ax1.set_yticklabels(df_plot["variant"])
    fig.suptitle("Hybrid Model Feature-Group Ablation Study (Stratified Test Set)", fontsize=13, y=1.01)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_confusion_and_calibration(
    y_true: np.ndarray,
    probs_uncal: np.ndarray,
    probs_cal: np.ndarray,
    model_name: str = "Hybrid Model",
    cal_label: str = "Validation Platt",
    probs_cal2: Optional[np.ndarray] = None,
    cal_label2: str = "Validation Isotonic",
    n_bins: int = 10,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot confusion matrix (left) and reliability diagram (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))

    y_pred = (probs_uncal >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Not Rec (0)", "Rec (1)"])
    ax1.set_yticklabels(["Not Rec (0)", "Rec (1)"])
    ax1.set_xlabel("Predicted Label (threshold=0.50)")
    ax1.set_ylabel("True Label")
    ax1.set_title(f"{model_name} Confusion Matrix (n={len(y_true):,})")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm.sum() * 100.0
            ax1.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    series_to_plot = [
        ("Uncalibrated", probs_uncal, PALETTE["blue"], "o"),
        (cal_label, probs_cal, PALETTE["green"], "s"),
    ]
    if probs_cal2 is not None:
        series_to_plot.append((cal_label2, probs_cal2, PALETTE["orange"], "^"))

    for label, probs, color, marker in series_to_plot:
        stats = calibration_bin_stats(y_true, probs, n_bins=n_bins).dropna()
        brier = brier_score_loss(y_true, np.clip(probs, 1e-6, 1 - 1e-6))
        ece = compute_ece(y_true, probs, n_bins=n_bins)
        ax2.plot(
            stats["mean_prob"],
            stats["frac_pos"],
            marker=marker,
            linewidth=2,
            color=color,
            label=f"{label} (Brier={brier:.4f}, ECE={ece:.4f})",
        )
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Empirical Positive Fraction")
    ax2.set_title(f"Reliability Diagram ({n_bins} Uniform Bins)")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_robustness_masking(
    rob_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot full-test and masked-subset metrics across recommendation-language masking conditions."""
    metrics_all = ["roc_auc", "pr_auc", "f1_macro"]
    metrics_sub = ["subset_roc_auc", "subset_pr_auc", "subset_f1_macro"]
    labels = ["ROC-AUC", "PR-AUC", "Macro-F1"]
    x = np.arange(len(rob_df))
    w = 0.25
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, m_cols, subtitle in [
        (ax1, metrics_all, f"All Test Reviews (n={int(rob_df['n_test'].iloc[0]):,})"),
        (ax2, metrics_sub, f"Explicit-Phrase Subset Only (n={int(rob_df['n_masked_subset'].iloc[0]):,})"),
    ]:
        for idx, (m, lbl, col) in enumerate(zip(m_cols, labels, colors)):
            bars = ax.bar(x + (idx - 1) * w, rob_df[m], width=w, color=col, label=lbl)
            for bar, v in zip(bars, rob_df[m]):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" -> ", "\n-> ") for c in rob_df["condition"]], fontsize=9)
        ax.set_ylim(0.84, 1.03)
        ax.set_title(subtitle)
        ax.grid(axis="y", alpha=0.25)

    ax1.set_ylabel("Score")
    ax2.legend(loc="lower right")
    fig.suptitle("Recommendation-Language Masking Robustness (TF-IDF + LR)", fontsize=13, y=1.02)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_subgroup_reliability(
    sub_df: pd.DataFrame,
    group_col: str,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Accuracy, Macro-F1, and ROC-AUC across passenger/review subgroups."""
    df_s = sub_df.sort_values("n_samples", ascending=True).copy()
    y = np.arange(len(df_s))
    h = 0.25

    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.8 * len(df_s))))
    ax.barh(y + h, df_s["roc_auc"], height=h, color=PALETTE["blue"], label="ROC-AUC")
    ax.barh(y, df_s["accuracy"], height=h, color=PALETTE["sky"], label="Accuracy")
    ax.barh(y - h, df_s["f1_macro"], height=h, color=PALETTE["vermilion"], label="Macro-F1")

    ylabels = [
        f"{row[group_col]} (n={int(row['n_samples']):,}, pos={row['pos_rate']:.1%})"
        for _, row in df_s.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlim(0.3, 1.05)
    ax.set_xlabel("Score")
    ax.set_title(title or f"Subgroup Reliability by {group_col.replace('_', ' ').title()}", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig

"""Evaluation metrics, subgroup diagnostics, text feature inspection, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute standard binary classification & calibration metrics."""
    y_prob_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob_clip >= threshold).astype(int)

    has_two_classes = len(np.unique(y_true)) >= 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_clip)) if has_two_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob_clip)) if has_two_classes else float("nan"),
        "log_loss": float(log_loss(y_true, y_prob_clip, labels=[0, 1])),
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
) -> pd.DataFrame:
    """Slice classification performance across a categorical column (validity check)."""
    work = df[[segment_col, target_col]].copy()
    work["y_prob"] = y_prob

    rows = []
    for seg_val, sub in work.groupby(segment_col):
        if len(sub) < min_count:
            continue
        metrics = compute_classification_metrics(
            sub[target_col].to_numpy(), sub["y_prob"].to_numpy()
        )
        metrics[segment_col] = str(seg_val)
        metrics["n_samples"] = len(sub)
        metrics["pos_rate"] = float(sub[target_col].mean())
        rows.append(metrics)

    cols = [segment_col, "n_samples", "pos_rate", "roc_auc", "pr_auc", "accuracy", "f1_macro", "log_loss"]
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
    ax.set_xlim(0, min(1.05, float(sorted_df[metric].max()) * 1.12))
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
    ax.set_title("ROC Curves — Zero-Leakage Recommendation Prediction")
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
        ax.bar(x + offset, vals, width=width, label=f"{row['segment']} (n={int(row['n_samples'])})")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in feature_cols], rotation=20, ha="right")
    ax.set_ylabel("Standardized Log-Odds Coefficient")
    ax.set_title("Sub-Rating Drivers of Airline Recommendation by Segment")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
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

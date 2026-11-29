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

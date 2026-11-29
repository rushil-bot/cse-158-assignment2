"""Evaluation metrics, subgroup diagnostics, text feature inspection, and plots."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

from .data_loader import SUBRATING_COLS, is_task1_forbidden

# Categorical colours in a fixed, colour-blind-checked order; a model keeps its colour
# and line style in every figure.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REFERENCE_GRAY = "#8a8a8a"
MODEL_STYLES: Dict[str, Tuple[str, object]] = {
    "Hybrid (Meta+TFIDF+Lex)": (SERIES_COLORS[0], "-"),
    "TF-IDF + LR": (SERIES_COLORS[1], "--"),
    "Metadata Bias (LR)": (SERIES_COLORS[2], "-."),
    "Airline-Segment LF": (SERIES_COLORS[3], ":"),
    "Airline Rate": (SERIES_COLORS[4], (0, (5, 1, 1, 1, 1, 1))),
    "Majority": (REFERENCE_GRAY, (0, (1, 3))),
}

VOLUME_TIERS = ["popular (>=50)", "mid (10-49)", "sparse (1-9)", "unseen (0)"]
RECOMMEND_PATTERN = r"(?i)\brecommend\w*"


def _style(name: str, index: int) -> Tuple[str, object]:
    return MODEL_STYLES.get(name, (SERIES_COLORS[index % len(SERIES_COLORS)], "-"))


def _recessive(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)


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
        "brier": float(brier_score_loss(y_true, y_prob_clip)),
        "ece": expected_calibration_error(y_true, y_prob_clip),
    }


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted mean |observed rate - mean prediction| over equal-width bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    gap = 0.0
    for b in np.unique(bins):
        mask = bins == b
        gap += mask.sum() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(gap / len(y_true))


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Decision threshold that maximises macro-F1; call it on validation data only."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y_true, (y_prob >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


_METRIC_FUNCTIONS = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "log_loss": lambda y, p: log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
    "f1_macro": lambda y, p: f1_score(y, (p >= 0.5).astype(int), average="macro", zero_division=0),
    "accuracy": lambda y, p: accuracy_score(y, (p >= 0.5).astype(int)),
}


def paired_bootstrap_difference(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metrics: Tuple[str, ...] = ("roc_auc", "pr_auc", "log_loss", "f1_macro"),
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """95% bootstrap interval for ``metric(a) - metric(b)`` on the same resampled reviews."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    draws: Dict[str, List[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        for m in metrics:
            fn = _METRIC_FUNCTIONS[m]
            draws[m].append(fn(y_true[idx], prob_a[idx]) - fn(y_true[idx], prob_b[idx]))
    rows = []
    for m in metrics:
        fn = _METRIC_FUNCTIONS[m]
        low, high = np.quantile(draws[m], [0.025, 0.975])
        rows.append(
            {
                "metric": m,
                "model_a": float(fn(y_true, prob_a)),
                "model_b": float(fn(y_true, prob_b)),
                "difference": float(fn(y_true, prob_a) - fn(y_true, prob_b)),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Split integrity and leakage checks
# ---------------------------------------------------------------------------


def _norm_body_series(df: pd.DataFrame) -> pd.Series:
    body_col = "review_text" if "review_text" in df.columns else "full_text"
    return (
        df[body_col]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )


def check_split_integrity(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Size, class balance, date range, and review overlap with the other two splits."""
    parts = {"train": train_df, "val": val_df, "test": test_df}
    keys = {name: set(zip(d["airline"], d["full_text"])) for name, d in parts.items()}
    body_col = "review_text" if "review_text" in train_df.columns else "full_text"
    bodies = {name: set(zip(d["airline"], d[body_col])) for name, d in parts.items()}
    norm_bodies = {name: set(_norm_body_series(d)) for name, d in parts.items()}
    rows = []
    for name, d in parts.items():
        others = [o for o in parts if o != name]
        rows.append(
            {
                "split": name,
                "rows": len(d),
                "pos_rate": float(d["recommended"].mean()),
                "first_date": d["date_parsed"].min().date(),
                "last_date": d["date_parsed"].max().date(),
                "missing_dates": int(d["date_parsed"].isna().sum()),
                "airlines": int(d["airline"].nunique()),
                "shared_airline_full_text": sum(len(keys[name] & keys[o]) for o in others),
                "shared_airline_body_only": sum(len(bodies[name] & bodies[o]) for o in others),
                "shared_norm_body": sum(len(norm_bodies[name] & norm_bodies[o]) for o in others),
            }
        )
    return pd.DataFrame(rows)


def assert_no_split_overlap(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Raise if any (airline, full_text) or normalized review body appears in more than one split."""
    table = check_split_integrity(train_df, val_df, test_df)
    if table["shared_airline_full_text"].sum() != 0 or table["shared_norm_body"].sum() != 0:
        raise ValueError(f"Reviews shared between splits:\n{table.to_string(index=False)}")


def check_rating_invariance(model, df: pd.DataFrame, seed: int = 0) -> Dict[str, float]:
    """Largest change in a model's output when the forbidden columns are shuffled or removed.

    A model that cannot see ratings or the label must return exactly 0.0 for both.
    """
    predict = model.predict_proba if hasattr(model, "predict_proba") else model.predict
    base = predict(df)
    forbidden = [c for c in df.columns if is_task1_forbidden(c)]
    shuffled = df.copy()
    order = np.random.default_rng(seed).permutation(len(df))
    for col in forbidden:
        shuffled[col] = df[col].to_numpy()[order]
    return {
        "max_change_shuffled": float(np.max(np.abs(predict(shuffled) - base))),
        "max_change_dropped": float(np.max(np.abs(predict(df.drop(columns=forbidden)) - base))),
    }


def mask_recommendation_phrases(df: pd.DataFrame, text_col: str = "full_text") -> pd.DataFrame:
    """Copy of df with every ``recommend*`` token removed from the review text."""
    out = df.copy()
    out[text_col] = out[text_col].fillna("").str.replace(RECOMMEND_PATTERN, " ", regex=True)
    return out


def airline_volume_tiers(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.Series:
    """Tier of each evaluated review's airline by how many training reviews it has."""
    counts = eval_df["airline"].map(train_df["airline"].value_counts()).fillna(0).to_numpy()
    labels = np.select([counts >= 50, counts >= 10, counts >= 1], VOLUME_TIERS[:3], default=VOLUME_TIERS[3])
    return pd.Series(pd.Categorical(labels, categories=VOLUME_TIERS, ordered=True), index=eval_df.index)


# ---------------------------------------------------------------------------
# Disagreement and error analysis
# ---------------------------------------------------------------------------


def find_disagreement_cases(
    df: pd.DataFrame,
    high: float = 4.0,
    low: float = 2.0,
    min_available: int = 3,
) -> pd.DataFrame:
    """Flag reviews whose sub-ratings and recommendation point in opposite directions.

    ``mean_subrating`` averages the on-scale (1-5) fields a review filled in, and is
    only used when at least ``min_available`` of them exist.
    """
    values = df[SUBRATING_COLS].astype(float)
    values = values.where((values >= 1) & (values <= 5))
    out = df.copy()
    out["n_subratings"] = values.notna().sum(axis=1)
    out["mean_subrating"] = values.mean(axis=1).where(out["n_subratings"] >= min_available)
    is_high = out["mean_subrating"] >= high
    is_low = out["mean_subrating"] <= low
    rec = out["recommended"] == 1
    out["pattern"] = np.select(
        [is_high & ~rec, is_low & rec, is_high & rec, is_low & ~rec, out["mean_subrating"].notna()],
        ["high ratings, not recommended", "low ratings, recommended",
         "high ratings, recommended", "low ratings, not recommended", "middling ratings"],
        default="too few sub-ratings",
    )
    return out


def lexicon_mention_rates(
    df: pd.DataFrame,
    lexicons: Dict[str, List[str]],
    group_col: str = "pattern",
    text_col: str = "full_text",
) -> pd.DataFrame:
    """Share of reviews in each group that mention each lexicon at least once."""
    lowered = df[text_col].fillna("").str.lower()
    hits = pd.DataFrame(
        {
            name: lowered.str.contains(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b", regex=True)
            for name, terms in lexicons.items()
        },
        index=df.index,
    )
    table = hits.groupby(df[group_col], observed=True).mean()
    table.insert(0, "n_reviews", df.groupby(group_col, observed=True).size())
    return table


def log_odds_terms(
    texts_a: pd.Series,
    texts_b: pd.Series,
    top_k: int = 15,
    min_df: int = 5,
    prior_strength: float = 500.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """N-grams over-represented in A (first frame) or B (second), as z-scored log odds.

    Counts are the number of reviews containing each term. Uses the
    informative-Dirichlet-prior estimate of Monroe, Colaresi & Quinn (2008), which
    keeps rare terms from dominating.
    """
    # binary=True counts reviews, so one long review cannot dominate a small group.
    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=min_df, stop_words="english", binary=True)
    counts = vectorizer.fit_transform(pd.concat([texts_a, texts_b]).fillna(""))
    a = np.asarray(counts[: len(texts_a)].sum(axis=0)).ravel().astype(float)
    b = np.asarray(counts[len(texts_a) :].sum(axis=0)).ravel().astype(float)
    prior = prior_strength * (a + b) / (a + b).sum()
    delta = np.log((a + prior) / (a.sum() + prior_strength - a - prior)) - np.log(
        (b + prior) / (b.sum() + prior_strength - b - prior)
    )
    z = delta / np.sqrt(1.0 / (a + prior) + 1.0 / (b + prior))
    table = pd.DataFrame(
        {"term": vectorizer.get_feature_names_out(), "z": z, "count_a": a.astype(int), "count_b": b.astype(int)}
    ).sort_values("z", ascending=False)
    return table.head(top_k).reset_index(drop=True), table.tail(top_k).iloc[::-1].reset_index(drop=True)


def excerpt(text: str, width: int = 420) -> str:
    """Start and end of a long review (verdicts usually sit at either end)."""
    text = " ".join(str(text).split())
    if len(text) <= width:
        return text
    head = int(width * 0.55)
    return text[:head].rsplit(" ", 1)[0] + " [...] " + text[-(width - head) :].split(" ", 1)[-1]


def collect_error_cases(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    k: int = 5,
    kind: str = "false_positive",
    width: int = 420,
) -> pd.DataFrame:
    """The k most confident false positives or false negatives, with review excerpts."""
    work = df.copy()
    work["p_recommend"] = y_prob
    if kind == "false_positive":
        errors = work[(work["recommended"] == 0) & (work["p_recommend"] >= threshold)]
        errors = errors.sort_values("p_recommend", ascending=False)
    elif kind == "false_negative":
        errors = work[(work["recommended"] == 1) & (work["p_recommend"] < threshold)]
        errors = errors.sort_values("p_recommend", ascending=True)
    else:
        raise ValueError("kind must be 'false_positive' or 'false_negative'.")
    errors = errors.head(k)
    return pd.DataFrame(
        {
            "airline": errors["airline"],
            "cabin": errors["cabin_type"],
            "year": errors["year"].astype("Int64"),
            "recommended": errors["recommended"],
            "p_recommend": errors["p_recommend"].round(3),
            "excerpt": [excerpt(t, width) for t in errors["full_text"]],
        }
    )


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
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
) -> plt.Figure:
    """Horizontal bar chart comparing models on a chosen metric (best model on top)."""
    lower_is_better = metric in ("log_loss", "brier", "ece", "rmse", "mae")
    sorted_df = results_df.sort_values(metric, ascending=not lower_is_better)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(sorted_df["model"], sorted_df[metric], color=SERIES_COLORS[0], height=0.62)
    ax.set_xlabel(metric.upper().replace("_", " ") + (" (lower is better)" if lower_is_better else ""))
    ax.set_title(title or f"Model Comparison ({metric.upper()})")
    top = float(sorted_df[metric].max())
    ax.set_xlim(0, top * 1.16)
    for bar, val in zip(bars, sorted_df[metric]):
        ax.text(val + top * 0.012, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    _recessive(ax, "x")
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_roc_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    save_path: Optional[str | Path] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "ROC Curves — Zero-Leakage Recommendation Prediction",
) -> plt.Figure:
    """Plot overlaid ROC curves for multiple models."""
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 5.5))
    for i, (name, probs) in enumerate(model_probs.items()):
        if np.ptp(probs) == 0:  # a constant predictor is the diagonal
            continue
        fpr, tpr, _ = roc_curve(y_true, probs)
        color, line = _style(name, i)
        ax.plot(fpr, tpr, color=color, linestyle=line, linewidth=2,
                label=f"{name} (AUC={roc_auc_score(y_true, probs):.3f})")
    color, line = _style("Majority", 0)
    ax.plot([0, 1], [0, 1], color=color, linestyle=line, linewidth=1.5, label="Majority / chance (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    _recessive(ax)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_pr_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    save_path: Optional[str | Path] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Precision-Recall Curves",
) -> plt.Figure:
    """Overlaid precision-recall curves; the flat reference line is the positive rate."""
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 5.5))
    prevalence = float(np.mean(y_true))
    for i, (name, probs) in enumerate(model_probs.items()):
        if np.ptp(probs) == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_true, probs)
        color, line = _style(name, i)
        ax.plot(recall, precision, color=color, linestyle=line, linewidth=2,
                label=f"{name} (AP={average_precision_score(y_true, probs):.3f})")
    color, line = _style("Majority", 0)
    ax.axhline(prevalence, color=color, linestyle=line, linewidth=1.5,
               label=f"Majority / prevalence ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.03)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="none")
    _recessive(ax)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_calibration_curves(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    n_bins: int = 10,
    save_path: Optional[str | Path] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Calibration (Reliability) Curves",
    min_bin_count: int = 20,
) -> plt.Figure:
    """Observed recommendation rate against mean predicted probability in equal-width bins.

    Bins with fewer than ``min_bin_count`` reviews are not drawn.
    """
    y_true = np.asarray(y_true, dtype=float)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], color=REFERENCE_GRAY, linewidth=1, label="Perfect calibration")
    for i, (name, probs) in enumerate(model_probs.items()):
        if np.ptp(probs) == 0:
            continue
        bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
        keep = [b for b in range(n_bins) if (bins == b).sum() >= min_bin_count]
        color, line = _style(name, i)
        ax.plot([probs[bins == b].mean() for b in keep], [y_true[bins == b].mean() for b in keep],
                color=color, linestyle=line, marker="o", markersize=5, linewidth=2,
                label=f"{name} (ECE={expected_calibration_error(y_true, probs, n_bins):.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted P(recommend)")
    ax.set_ylabel("Observed recommendation rate")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    _recessive(ax)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_top_ngrams(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Strongest n-gram weights",
) -> plt.Figure:
    """Side-by-side bars of the most positive and most negative n-gram log-odds weights."""
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, 0.27 * len(pos_df))))
    panels = [(axes[0], pos_df, SERIES_COLORS[0], "Toward recommended"),
              (axes[1], neg_df, SERIES_COLORS[7], "Toward not recommended")]
    limit = max(pos_df["weight"].abs().max(), neg_df["weight"].abs().max()) * 1.08
    for ax, frame, color, label in panels:
        ax.barh(frame["term"].iloc[::-1], frame["weight"].abs().iloc[::-1], color=color, height=0.7)
        ax.set_xlim(0, limit)
        ax.set_xlabel("|log-odds weight|")
        ax.set_title(label)
        _recessive(ax, "x")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_lexicon_weights(
    weights_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Hybrid model: lexicon & length feature weights",
) -> plt.Figure:
    """Signed log-odds weight per standardised domain feature (one series per column)."""
    frame = weights_df.set_index("feature") if "feature" in weights_df.columns else weights_df
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(frame))
    height = 0.8 / frame.shape[1]
    for i, col in enumerate(frame.columns):
        ax.barh(y + (i - (frame.shape[1] - 1) / 2) * height, frame[col], height=height * 0.9,
                color=SERIES_COLORS[i], label=str(col))
    ax.set_yticks(y)
    ax.set_yticklabels(frame.index)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Log-odds per standard deviation (positive = toward recommended)")
    ax.set_title(title)
    if frame.shape[1] > 1:
        ax.legend(frameon=False)
    _recessive(ax, "x")
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_subrating_drivers(
    drivers_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    title: str = "Sub-Rating Associations with Recommendation by Segment",
    ylabel: str = "Standardized Log-Odds Coefficient",
) -> plt.Figure:
    """Grouped bar chart of standardized sub-rating coefficients across segments."""
    feature_cols = [c for c in SUBRATING_COLS if c in drivers_df.columns]
    n_seg = len(drivers_df)
    x = np.arange(len(feature_cols))
    width = 0.8 / max(1, n_seg)

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, (_, row) in enumerate(drivers_df.iterrows()):
        vals = [row[c] for c in feature_cols]
        offset = (idx - (n_seg - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.9, color=SERIES_COLORS[idx % len(SERIES_COLORS)],
               label=f"{row['segment']} (n={int(row['n_samples']):,})")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in feature_cols], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    _recessive(ax, "y")
    fig.tight_layout()
    _save_fig_if_requested(fig, save_path)
    return fig


def plot_driver_intervals(
    summary: pd.DataFrame,
    ax: plt.Axes,
    title: str,
    xlabel: str,
    features: Optional[List[str]] = None,
    segments: Optional[List[str]] = None,
) -> None:
    """Dot-and-interval plot of bootstrap driver coefficients, one colour per segment."""
    features = features or SUBRATING_COLS
    segments = segments or list(summary["segment"].unique())
    markers = ["o", "s", "^", "D", "v"]
    step = 0.72 / max(1, len(segments))
    for i, segment in enumerate(segments):
        sub = summary[summary["segment"] == segment].set_index("feature").loc[features]
        y = np.arange(len(features)) + (i - (len(segments) - 1) / 2) * step
        ax.errorbar(sub["coef"], y, xerr=[sub["coef"] - sub["ci_low"], sub["ci_high"] - sub["coef"]],
                    fmt=markers[i % len(markers)], markersize=5, linewidth=1.4, color=SERIES_COLORS[i],
                    label=f"{segment} (n={int(sub['n_samples'].iloc[0]):,})")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(np.arange(len(features)))
    ax.set_yticklabels([f.replace("_", " ").title() for f in features])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _recessive(ax, "x")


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
    """Plot sub-rating missingness by period and the overall-rating distribution."""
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
        repaired = "overall_rating_repaired" in df.columns
        rating_col = "overall_rating_repaired" if repaired else "overall_rating"
        n_missing = int(df[rating_col].isna().sum())
        valid = df.dropna(subset=[rating_col]).copy()
        valid["overall_int"] = valid[rating_col].round().astype(int)
        counts = valid.groupby(["overall_int", "recommended"]).size().unstack(fill_value=0)
        ratings = counts.index.to_numpy()
        neg_counts = counts[0].to_numpy() if 0 in counts.columns else np.zeros_like(ratings)
        pos_counts = counts[1].to_numpy() if 1 in counts.columns else np.zeros_like(ratings)
        ax2.bar(ratings, neg_counts, color="#e53e3e", alpha=0.85, label="Not Recommended (0)")
        ax2.bar(ratings, pos_counts, bottom=neg_counts, color="#38a169", alpha=0.85, label="Recommended (1)")
        if repaired and 10 in ratings:
            at_ten = int(np.where(ratings == 10)[0][0])
            ax2.bar(10, pos_counts[at_ten], bottom=neg_counts[at_ten], color="none", edgecolor="#1a4731",
                    hatch="///", linewidth=0.6, label="Stored as '1' in the CSV (set to 10)")
        ax2.set_xticks(ratings)
        ax2.set_xlabel("Overall Rating (1–10)" if repaired else "Overall Rating")
        ax2.set_ylabel("Review Count")
        suffix = "After Restoring Truncated 10s" if repaired else "As Stored"
        ax2.set_title(f"Overall Rating {suffix} ({n_missing:,} Missing Excluded)")
        ax2.legend(loc="upper center")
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

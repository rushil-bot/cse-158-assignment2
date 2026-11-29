"""Validation-set hyperparameter search.

Nothing here accepts a test frame: candidates are fit on ``train_df`` and ranked on
``val_df`` only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid

from .baselines import (
    DEFAULT_CAT_COLS,
    AirlineRateBaseline,
    MetadataBiasClassifier,
    MetadataBiasRegressor,
    RatingAirlineMeanBaseline,
    TfidfRatingRegressor,
    TfidfTextClassifier,
)
from .evaluate import compute_classification_metrics, compute_regression_metrics
from .models import AirlineSegmentLatentFactor, HybridRecommendationClassifier

_ROUTE_COLS = [*DEFAULT_CAT_COLS, "route", "aircraft"]

# name -> (model class, fixed constructor arguments, searched grid)
SEARCH_SPACES: Dict[str, Tuple[type, Dict[str, Any], Dict[str, List[Any]]]] = {
    "Airline Rate": (
        AirlineRateBaseline,
        {},
        {"smoothing": [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
    ),
    "Metadata Bias (LR)": (
        MetadataBiasClassifier,
        {},
        {"cat_cols": [DEFAULT_CAT_COLS, _ROUTE_COLS], "C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    "Airline-Segment LF": (
        AirlineSegmentLatentFactor,
        {"n_epochs": 25, "lr": 0.03},
        {"n_factors": [0, 2, 4, 8, 16], "reg": [0.005, 0.02, 0.08, 0.2]},
    ),
    "TF-IDF + LR": (
        TfidfTextClassifier,
        {"max_features": 50000},
        {"stop_words": ["english", None], "min_df": [2, 5, 10], "C": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]},
    ),
    "Hybrid (Meta+TFIDF+Lex)": (
        HybridRecommendationClassifier,
        {"max_features": 50000},
        {
            "cat_cols": [DEFAULT_CAT_COLS, _ROUTE_COLS],
            "stop_words": ["english", None],
            "min_df": [3, 10],
            "C": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        },
    ),
    "Airline Mean Rating": (
        RatingAirlineMeanBaseline,
        {},
        {"smoothing": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]},
    ),
    "Metadata Bias (Ridge)": (
        MetadataBiasRegressor,
        {},
        {"alpha": [0.3, 1.0, 3.0, 10.0, 30.0]},
    ),
    "TF-IDF + Ridge": (
        TfidfRatingRegressor,
        {"max_features": 50000},
        {"stop_words": ["english", None], "min_df": [2, 5], "alpha": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]},
    ),
}

_LOWER_IS_BETTER = {"log_loss", "brier", "ece", "rmse", "mae"}


def _score_candidate(
    cls: type,
    kwargs: Dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str,
    task: str,
) -> Dict[str, float]:
    model = cls(**kwargs).fit(train_df, target_col=target_col)
    if task == "classification":
        return compute_classification_metrics(val_df[target_col].to_numpy(), model.predict_proba(val_df))
    valid = val_df.dropna(subset=[target_col])
    return compute_regression_metrics(valid[target_col].to_numpy(dtype=float), model.predict(valid))


def tune_on_validation(
    cls: type,
    param_grid: Dict[str, List[Any]],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fixed: Optional[Dict[str, Any]] = None,
    target_col: str = "recommended",
    task: str = "classification",
    metric: Optional[str] = None,
    n_jobs: int = 1,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Grid search on the validation split.

    Returns ``(best_kwargs, table)``. ``best_kwargs`` includes the fixed arguments,
    so ``cls(**best_kwargs)`` rebuilds the winner. The table is sorted best-first by
    ``metric`` (log loss for classifiers, RMSE for regressors).
    """
    metric = metric or ("log_loss" if task == "classification" else "rmse")
    fixed = dict(fixed or {})
    candidates = list(ParameterGrid(param_grid))
    # max_nbytes=None: send frames to workers directly (no memory-mapped temp folders).
    scores = Parallel(n_jobs=n_jobs, max_nbytes=None)(
        delayed(_score_candidate)(cls, {**fixed, **params}, train_df, val_df, target_col, task)
        for params in candidates
    )

    rows = []
    for params, result in zip(candidates, scores):
        shown = {k: ("+".join(v) if isinstance(v, list) else ("none" if v is None else v)) for k, v in params.items()}
        rows.append({**shown, **result})
    table = pd.DataFrame(rows)
    order = table[metric].sort_values(ascending=metric in _LOWER_IS_BETTER, kind="mergesort").index
    best = {**fixed, **candidates[int(order[0])]}
    return best, table.loc[order].reset_index(drop=True)


def tune_model(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: Optional[str] = None,
    n_jobs: int = 1,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Tune one of the models registered in ``SEARCH_SPACES``."""
    cls, fixed, grid = SEARCH_SPACES[name]
    regression = cls in (RatingAirlineMeanBaseline, MetadataBiasRegressor, TfidfRatingRegressor)
    return tune_on_validation(
        cls,
        grid,
        train_df,
        val_df,
        fixed=fixed,
        target_col=target_col or ("overall_rating" if regression else "recommended"),
        task="regression" if regression else "classification",
        n_jobs=n_jobs,
    )

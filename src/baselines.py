"""CSE 158/258 baseline models for airline recommendation and rating prediction.

Every model builds its inputs through ``task1_inputs``, which drops the rating
columns and the target before a single feature is computed. ``feature_columns``
lists what each model actually reads, so the notebook can audit it.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder

from .data_loader import assert_no_task1_leakage, task1_inputs

DEFAULT_CAT_COLS: List[str] = ["airline", "cabin_type", "traveller_type", "verified"]
RATING_MIN, RATING_MAX = 1.0, 10.0
# scikit-learn's default tolerance (1e-4) stops early enough that validation log loss
# moves in the third decimal with the BLAS thread count; this keeps rankings stable.
SOLVER_TOL = 1e-6
MAX_ITER = 20000


class _ProbabilisticClassifier:
    """Shared thresholding for the binary Task 1 models."""

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class MajorityBaseline(_ProbabilisticClassifier):
    """Predicts the training set positive rate for every example."""

    feature_columns: List[str] = []

    def __init__(self) -> None:
        self.pos_rate_: float = 0.5

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "MajorityBaseline":
        _ = task1_inputs(df, self.feature_columns)
        self.pos_rate_ = float(df[target_col].mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = task1_inputs(df, self.feature_columns)
        return np.full(len(X), self.pos_rate_, dtype=float)


class AirlineRateBaseline(_ProbabilisticClassifier):
    """Smoothed per-airline historical recommendation rate (Bayes-smoothed popularity).

    ``p_a = (positives_a + k * global_rate) / (n_a + k)``; unseen airlines get the
    global training rate.
    """

    feature_columns: List[str] = ["airline"]

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_rate_: float = 0.5
        self.airline_rates_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "AirlineRateBaseline":
        X = task1_inputs(df, self.feature_columns)
        y = df[target_col]
        self.global_rate_ = float(y.mean())
        grouped = y.groupby(X["airline"]).agg(["sum", "count"])
        smoothed = (grouped["sum"] + self.smoothing * self.global_rate_) / (
            grouped["count"] + self.smoothing
        )
        self.airline_rates_ = smoothed.to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = task1_inputs(df, self.feature_columns)
        return X["airline"].map(self.airline_rates_).fillna(self.global_rate_).to_numpy(dtype=float)


class MetadataBiasClassifier(_ProbabilisticClassifier):
    """CSE 158/258 additive bias model via L2 Logistic Regression over categorical context."""

    def __init__(
        self,
        cat_cols: Optional[List[str]] = None,
        C: float = 1.0,
    ) -> None:
        self.cat_cols = list(cat_cols or DEFAULT_CAT_COLS)
        assert_no_task1_leakage(self.cat_cols)
        self.C = C
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.clf = LogisticRegression(C=C, tol=SOLVER_TOL, max_iter=MAX_ITER)

    @property
    def feature_columns(self) -> List[str]:
        return list(self.cat_cols)

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "MetadataBiasClassifier":
        X = self.encoder.fit_transform(task1_inputs(df, self.cat_cols))
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.encoder.transform(task1_inputs(df, self.cat_cols))
        return self.clf.predict_proba(X)[:, 1]


def make_tfidf_vectorizer(
    max_features: int,
    ngram_range: tuple[int, int],
    min_df: int,
    stop_words: Optional[str],
) -> TfidfVectorizer:
    """Sublinear-TF, L2-normalised TF-IDF shared by all text models.

    Note that scikit-learn's ``"english"`` stop list contains "not", "no" and
    "never", so ``stop_words`` is a real modelling choice for sentiment text.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        stop_words=stop_words,
    )


class TfidfTextClassifier(_ProbabilisticClassifier):
    """Course baseline: TF-IDF n-grams + L2-regularized Logistic Regression."""

    def __init__(
        self,
        text_col: str = "full_text",
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        C: float = 2.0,
        stop_words: Optional[str] = "english",
    ) -> None:
        assert_no_task1_leakage([text_col])
        self.text_col = text_col
        self.vectorizer = make_tfidf_vectorizer(max_features, ngram_range, min_df, stop_words)
        self.clf = LogisticRegression(C=C, tol=SOLVER_TOL, max_iter=MAX_ITER)

    @property
    def feature_columns(self) -> List[str]:
        return [self.text_col]

    def _texts(self, df: pd.DataFrame) -> pd.Series:
        return task1_inputs(df, [self.text_col])[self.text_col].fillna("")

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "TfidfTextClassifier":
        X = self.vectorizer.fit_transform(self._texts(df))
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.vectorizer.transform(self._texts(df))
        return self.clf.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# overall_rating regression (secondary task)
# ---------------------------------------------------------------------------


class RatingGlobalMeanBaseline:
    """Trivial regressor: the training mean rating for every review."""

    feature_columns: List[str] = []

    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, df: pd.DataFrame, target_col: str = "overall_rating") -> "RatingGlobalMeanBaseline":
        self.mean_ = float(df[target_col].dropna().mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mean_, dtype=float)


class RatingAirlineMeanBaseline:
    """Smoothed per-airline mean rating: ``(sum_a + k * mean) / (n_a + k)``."""

    feature_columns: List[str] = ["airline"]

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_mean_: float = 0.0
        self.airline_means_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame, target_col: str = "overall_rating") -> "RatingAirlineMeanBaseline":
        valid = df.dropna(subset=[target_col])
        X = task1_inputs(valid, self.feature_columns)
        y = valid[target_col].astype(float)
        self.global_mean_ = float(y.mean())
        grouped = y.groupby(X["airline"]).agg(["sum", "count"])
        smoothed = (grouped["sum"] + self.smoothing * self.global_mean_) / (
            grouped["count"] + self.smoothing
        )
        self.airline_means_ = smoothed.to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = task1_inputs(df, self.feature_columns)
        return X["airline"].map(self.airline_means_).fillna(self.global_mean_).to_numpy(dtype=float)


class MetadataBiasRegressor:
    """Course bias model for ratings: ``alpha + b_airline + b_cabin + ...`` fit by Ridge."""

    def __init__(self, cat_cols: Optional[List[str]] = None, alpha: float = 3.0) -> None:
        self.cat_cols = list(cat_cols or DEFAULT_CAT_COLS)
        assert_no_task1_leakage(self.cat_cols)
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.reg = Ridge(alpha=alpha, tol=SOLVER_TOL)

    @property
    def feature_columns(self) -> List[str]:
        return list(self.cat_cols)

    def fit(self, df: pd.DataFrame, target_col: str = "overall_rating") -> "MetadataBiasRegressor":
        valid = df.dropna(subset=[target_col])
        X = self.encoder.fit_transform(task1_inputs(valid, self.cat_cols))
        self.reg.fit(X, valid[target_col].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.encoder.transform(task1_inputs(df, self.cat_cols))
        return np.clip(self.reg.predict(X), RATING_MIN, RATING_MAX)


class TfidfRatingRegressor:
    """Course baseline for overall_rating regression: TF-IDF + Ridge Regression."""

    def __init__(
        self,
        text_col: str = "full_text",
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        alpha: float = 2.0,
        stop_words: Optional[str] = "english",
    ) -> None:
        assert_no_task1_leakage([text_col])
        self.text_col = text_col
        self.vectorizer = make_tfidf_vectorizer(max_features, ngram_range, min_df, stop_words)
        self.reg = Ridge(alpha=alpha, tol=SOLVER_TOL)

    @property
    def feature_columns(self) -> List[str]:
        return [self.text_col]

    def _texts(self, df: pd.DataFrame) -> pd.Series:
        return task1_inputs(df, [self.text_col])[self.text_col].fillna("")

    def fit(self, df: pd.DataFrame, target_col: str = "overall_rating") -> "TfidfRatingRegressor":
        valid = df.dropna(subset=[target_col])
        X = self.vectorizer.fit_transform(self._texts(valid))
        self.reg.fit(X, valid[target_col].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.vectorizer.transform(self._texts(df))
        return np.clip(self.reg.predict(X), RATING_MIN, RATING_MAX)

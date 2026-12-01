"""CSE 158/258 baseline models for airline recommendation and rating prediction."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder

from .data_loader import assert_no_task1_leakage


class MajorityBaseline:
    """Predicts the training set positive rate for every example."""

    def __init__(self) -> None:
        self.pos_rate_: float = 0.5

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "MajorityBaseline":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        self.pos_rate_ = float(df[target_col].mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.pos_rate_, dtype=float)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class AirlineRateBaseline:
    """Smoothed per-airline historical recommendation rate (Bayes-smoothed popularity)."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_rate_: float = 0.5
        self.airline_rates_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "AirlineRateBaseline":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        self.global_rate_ = float(df[target_col].mean())
        grouped = df.groupby("airline")[target_col].agg(["sum", "count"])
        smoothed = (grouped["sum"] + self.smoothing * self.global_rate_) / (
            grouped["count"] + self.smoothing
        )
        self.airline_rates_ = smoothed.to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return df["airline"].map(self.airline_rates_).fillna(self.global_rate_).to_numpy(dtype=float)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class MetadataBiasClassifier:
    """CSE 158/258 additive bias model via L2 Logistic Regression over categorical context."""

    def __init__(
        self,
        cat_cols: Optional[List[str]] = None,
        C: float = 1.0,
    ) -> None:
        self.cat_cols = cat_cols or ["airline", "cabin_type", "traveller_type", "verified"]
        self.C = C
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.clf = LogisticRegression(C=C, max_iter=1000)

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "MetadataBiasClassifier":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        X = self.encoder.fit_transform(df[self.cat_cols])
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.encoder.transform(df[self.cat_cols])
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class TfidfTextClassifier:
    """Course baseline: TF-IDF n-grams + L2-regularized Logistic Regression."""

    def __init__(
        self,
        text_col: str = "full_text",
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        C: float = 2.0,
    ) -> None:
        self.text_col = text_col
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            stop_words="english",
        )
        self.clf = LogisticRegression(C=C, max_iter=1000)

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "TfidfTextClassifier":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        X = self.vectorizer.fit_transform(df[self.text_col].fillna(""))
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.vectorizer.transform(df[self.text_col].fillna(""))
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class TfidfRatingRegressor:
    """Course baseline for overall_rating regression: TF-IDF + Ridge Regression."""

    def __init__(
        self,
        text_col: str = "full_text",
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        alpha: float = 2.0,
        min_rating: float = 1.0,
        max_rating: float = 9.0,
    ) -> None:
        self.text_col = text_col
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            stop_words="english",
        )
        self.reg = Ridge(alpha=alpha)

    def fit(self, df: pd.DataFrame, target_col: str = "overall_rating") -> "TfidfRatingRegressor":
        valid = df.dropna(subset=[target_col])
        X = self.vectorizer.fit_transform(valid[self.text_col].fillna(""))
        self.reg.fit(X, valid[target_col].to_numpy(dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.vectorizer.transform(df[self.text_col].fillna(""))
        return np.clip(self.reg.predict(X), self.min_rating, self.max_rating)

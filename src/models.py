"""Extended hybrid, latent-factor, and sub-rating driver models for airline reviews."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_loader import SUBRATING_COLS, assert_no_task1_leakage

DOMAIN_LEXICONS: Dict[str, List[str]] = {
    "lex_delay_cancel": [
        "delay", "delayed", "late", "cancel", "cancelled", "canceled", "missed", "hours", "wait", "waiting"
    ],
    "lex_baggage": ["baggage", "luggage", "bag", "bags", "lost", "damaged", "missing"],
    "lex_seat_legroom": ["legroom", "cramped", "tight", "narrow", "recline", "uncomfortable", "spacious"],
    "lex_crew_service": ["rude", "unhelpful", "friendly", "attentive", "polite", "professional", "smile"],
    "lex_fees_refund": ["refund", "fee", "fees", "charge", "charged", "overpriced", "hidden", "voucher"],
}


def extract_domain_features(
    df: pd.DataFrame,
    text_col: str = "full_text",
    mode: str = "all",
) -> np.ndarray:
    """Compute lightweight, interpretable text & aviation pain-point features."""
    texts = df[text_col].fillna("").astype(str)
    lowered = texts.str.lower()

    length_feats = [
        np.log1p(texts.str.len()).to_numpy(),
        np.log1p(texts.str.split().str.len()).to_numpy(),
        texts.str.count("!").to_numpy(),
    ]
    lexicon_feats = []
    for terms in DOMAIN_LEXICONS.values():
        pattern = r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b"
        lexicon_feats.append(lowered.str.count(pattern).to_numpy())

    if mode == "all":
        feats = length_feats + lexicon_feats
    elif mode == "lexicon_only":
        feats = lexicon_feats
    elif mode == "length_only":
        feats = length_feats
    else:
        raise ValueError(f"Unknown domain feature mode '{mode}'.")

    return np.column_stack(feats).astype(float)


def get_domain_feature_names(mode: str = "all") -> List[str]:
    """Return ordered names corresponding to extract_domain_features()."""
    length_names = ["log_char_len", "log_word_len", "exclamation_count"]
    lex_names = list(DOMAIN_LEXICONS.keys())
    if mode == "all":
        return length_names + lex_names
    if mode == "lexicon_only":
        return lex_names
    if mode == "length_only":
        return length_names
    raise ValueError(f"Unknown domain feature mode '{mode}'.")


class HybridRecommendationClassifier:
    """Combines Metadata Bias + TF-IDF n-grams + Aviation Domain Lexicon features."""

    def __init__(
        self,
        cat_cols: Optional[List[str]] = None,
        text_col: str = "full_text",
        max_features: int = 25000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        C: float = 2.0,
        use_metadata: bool = True,
        use_tfidf: bool = True,
        use_domain: bool = True,
        domain_mode: str = "all",
    ) -> None:
        if not (use_metadata or use_tfidf or use_domain):
            raise ValueError("At least one of use_metadata, use_tfidf, or use_domain must be True.")
        self.cat_cols = cat_cols or ["airline", "cabin_type", "traveller_type", "verified"]
        self.text_col = text_col
        self.use_metadata = use_metadata
        self.use_tfidf = use_tfidf
        self.use_domain = use_domain
        self.domain_mode = domain_mode
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            stop_words="english",
        )
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=1500)

    def _build_features(self, df: pd.DataFrame, fit: bool) -> csr_matrix:
        blocks = []
        if self.use_metadata:
            X_cat = self.encoder.fit_transform(df[self.cat_cols]) if fit else self.encoder.transform(df[self.cat_cols])
            blocks.append(X_cat)
        if self.use_tfidf:
            texts = df[self.text_col].fillna("")
            X_txt = self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
            blocks.append(X_txt)
        if self.use_domain:
            dom_raw = extract_domain_features(df, self.text_col, mode=self.domain_mode)
            X_dom = self.scaler.fit_transform(dom_raw) if fit else self.scaler.transform(dom_raw)
            blocks.append(csr_matrix(X_dom))
        return hstack(blocks).tocsr() if len(blocks) > 1 else blocks[0].tocsr()

    def get_feature_names(self) -> List[str]:
        """Return aligned feature names across all enabled blocks."""
        names: List[str] = []
        if self.use_metadata:
            names.extend([f"meta:{n}" for n in self.encoder.get_feature_names_out(self.cat_cols)])
        if self.use_tfidf:
            names.extend([f"tfidf:{n}" for n in self.vectorizer.get_feature_names_out()])
        if self.use_domain:
            names.extend([f"dom:{n}" for n in get_domain_feature_names(self.domain_mode)])
        return names

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "HybridRecommendationClassifier":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        X = self._build_features(df, fit=True)
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_features(df, fit=False)
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


class AirlineSegmentLatentFactor:
    """
    CSE 158/258 regularized bias + latent-factor model for (airline, segment) pairs:
        p(y=1 | a, s) = sigmoid(alpha + b_a + b_s + gamma_a^T gamma_s)
    where segment s is e.g. `cabin_type | traveller_type`.
    """

    def __init__(
        self,
        n_factors: int = 8,
        lr: float = 0.03,
        reg: float = 0.02,
        n_epochs: int = 25,
        seed: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed
        self.airline_to_idx: Dict[str, int] = {}
        self.seg_to_idx: Dict[str, int] = {}
        self.alpha: float = 0.0
        self.b_a: np.ndarray = np.array([])
        self.b_s: np.ndarray = np.array([])
        self.P: np.ndarray = np.array([])
        self.Q: np.ndarray = np.array([])

    @staticmethod
    def _make_segment(df: pd.DataFrame) -> pd.Series:
        return df["cabin_type"].astype(str) + " | " + df["traveller_type"].astype(str)

    @staticmethod
    def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
        z_clip = np.clip(z, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "AirlineSegmentLatentFactor":
        if target_col == "recommended":
            assert_no_task1_leakage(df.columns, allow_target=True)
        rng = np.random.default_rng(self.seed)
        airlines = df["airline"].astype(str).tolist()
        segs = self._make_segment(df).tolist()
        y = df[target_col].to_numpy(dtype=float)

        uniq_a = sorted(set(airlines))
        uniq_s = sorted(set(segs))
        self.airline_to_idx = {a: i for i, a in enumerate(uniq_a)}
        self.seg_to_idx = {s: i for i, s in enumerate(uniq_s)}

        a_idx = np.array([self.airline_to_idx[a] for a in airlines])
        s_idx = np.array([self.seg_to_idx[s] for s in segs])

        p_mean = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        self.alpha = float(np.log(p_mean / (1.0 - p_mean)))
        self.b_a = np.zeros(len(uniq_a))
        self.b_s = np.zeros(len(uniq_s))
        self.P = rng.normal(0.0, 0.05, size=(len(uniq_a), self.n_factors))
        self.Q = rng.normal(0.0, 0.05, size=(len(uniq_s), self.n_factors))

        order = np.arange(len(y))
        for _ in range(self.n_epochs):
            rng.shuffle(order)
            for idx in order:
                ai = a_idx[idx]
                si = s_idx[idx]
                score = self.alpha + self.b_a[ai] + self.b_s[si] + float(np.dot(self.P[ai], self.Q[si]))
                pred = float(self._sigmoid(score))
                err = pred - y[idx]

                self.alpha -= self.lr * err
                self.b_a[ai] -= self.lr * (err + self.reg * self.b_a[ai])
                self.b_s[si] -= self.lr * (err + self.reg * self.b_s[si])

                p_old = self.P[ai].copy()
                self.P[ai] -= self.lr * (err * self.Q[si] + self.reg * self.P[ai])
                self.Q[si] -= self.lr * (err * p_old + self.reg * self.Q[si])

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        segs = self._make_segment(df).tolist()
        probs = np.zeros(len(df), dtype=float)
        for i, (a, s) in enumerate(zip(df["airline"].astype(str), segs)):
            ai = self.airline_to_idx.get(a)
            si = self.seg_to_idx.get(s)
            score = self.alpha
            if ai is not None:
                score += self.b_a[ai]
            if si is not None:
                score += self.b_s[si]
            if ai is not None and si is not None:
                score += float(np.dot(self.P[ai], self.Q[si]))
            probs[i] = float(self._sigmoid(score))
        return probs

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)


def analyze_subrating_drivers(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    min_group_size: int = 50,
    target_col: str = "recommended",
    include_missing_indicators: bool = True,
    C: float = 1.0,
) -> pd.DataFrame:
    """
    Task 2 diagnostic helper: fit standardized L2 Logistic Regression over numeric
    sub-ratings (plus missingness indicators by default) to measure aspect importance
    overall or per segment (e.g. cabin_type, traveller_type).
    """
    available_cols = [c for c in SUBRATING_COLS if c in df.columns]
    if not available_cols:
        raise ValueError("No sub-rating columns found in DataFrame.")

    def _fit_group(sub: pd.DataFrame, label: str) -> Optional[Dict[str, float]]:
        if len(sub) < min_group_size or sub[target_col].nunique() < 2:
            return None
        raw_vals = sub[available_cols]
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        X_num = scaler.fit_transform(imputer.fit_transform(raw_vals))
        if include_missing_indicators:
            miss_ind = raw_vals.isna().to_numpy(dtype=float)
            X = np.hstack([X_num, miss_ind])
        else:
            X = X_num
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(X, sub[target_col].to_numpy())
        row: Dict[str, float] = {"segment": label, "n_samples": float(len(sub))}
        for col, coef in zip(available_cols, clf.coef_[0][: len(available_cols)]):
            row[col] = float(coef)
        return row

    rows: List[Dict[str, float]] = []
    if group_col is None:
        res = _fit_group(df, "All Reviews")
        if res is not None:
            rows.append(res)
    else:
        for group_val, sub_df in df.groupby(group_col):
            res = _fit_group(sub_df, str(group_val))
            if res is not None:
                rows.append(res)

    return pd.DataFrame(rows)


def analyze_subrating_bivariate(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    min_group_size: int = 50,
    target_col: str = "recommended",
) -> pd.DataFrame:
    """
    Compute pairwise Pearson correlations between each numeric sub-rating and target
    (ignoring missing values pairwise) to complement multivariate logistic coefficients.
    """
    available_cols = [c for c in SUBRATING_COLS if c in df.columns]
    if not available_cols:
        raise ValueError("No sub-rating columns found in DataFrame.")

    def _corr_group(sub: pd.DataFrame, label: str) -> Optional[Dict[str, float]]:
        if len(sub) < min_group_size or sub[target_col].nunique() < 2:
            return None
        row: Dict[str, float] = {"segment": label, "n_samples": float(len(sub))}
        for col in available_cols:
            valid = sub[[col, target_col]].dropna()
            if len(valid) >= 20 and valid[col].nunique() > 1 and valid[target_col].nunique() > 1:
                row[col] = float(valid[col].corr(valid[target_col]))
            else:
                row[col] = float("nan")
        return row

    rows: List[Dict[str, float]] = []
    if group_col is None:
        res = _corr_group(df, "All Reviews")
        if res is not None:
            rows.append(res)
    else:
        for group_val, sub_df in df.groupby(group_col):
            res = _corr_group(sub_df, str(group_val))
            if res is not None:
                rows.append(res)

    return pd.DataFrame(rows)

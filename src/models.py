"""Extended hybrid, latent-factor, and sub-rating driver models for airline reviews.

Two groups that must not be mixed:

* Task 1 (``HybridRecommendationClassifier``, ``AirlineSegmentLatentFactor``) reads
  only flight context and review text, through ``task1_inputs``.
* Task 2 (``SubratingDriverModel`` and the helpers around it) reads the numeric
  sub-ratings *on purpose*. Its coefficients describe associations between answers
  given on the same review form; it is not a Task 1 predictor.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baselines import DEFAULT_CAT_COLS, MAX_ITER, SOLVER_TOL, make_tfidf_vectorizer
from .data_loader import SUBRATING_COLS, assert_no_task1_leakage, task1_inputs

DOMAIN_LEXICONS: Dict[str, List[str]] = {
    "lex_delay_cancel": [
        "delay", "delayed", "late", "cancel", "cancelled", "canceled", "missed", "hours", "wait", "waiting"
    ],
    "lex_baggage": ["baggage", "luggage", "bag", "bags", "lost", "damaged", "missing"],
    "lex_seat_legroom": ["legroom", "cramped", "tight", "narrow", "recline", "uncomfortable", "spacious"],
    "lex_crew_service": ["rude", "unhelpful", "friendly", "attentive", "polite", "professional", "smile"],
    "lex_fees_refund": ["refund", "fee", "fees", "charge", "charged", "overpriced", "hidden", "voucher"],
}

DOMAIN_FEATURE_NAMES: List[str] = ["log_chars", "log_words", "exclamations", *DOMAIN_LEXICONS]


def lexicon_pattern(terms: List[str]) -> str:
    return r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b"


def extract_domain_features(df: pd.DataFrame, text_col: str = "full_text") -> np.ndarray:
    """Compute lightweight, interpretable text & aviation pain-point features."""
    texts = df[text_col].fillna("").astype(str)
    lowered = texts.str.lower()

    feats = []
    feats.append(np.log1p(texts.str.len()).to_numpy())
    feats.append(np.log1p(texts.str.split().str.len()).to_numpy())
    feats.append(texts.str.count("!").to_numpy())

    for terms in DOMAIN_LEXICONS.values():
        feats.append(lowered.str.count(lexicon_pattern(terms)).to_numpy())

    return np.column_stack(feats).astype(float)


class HybridRecommendationClassifier:
    """Combines Metadata Bias + TF-IDF n-grams + Aviation Domain Lexicon features.

    ``use_metadata`` / ``use_lexicon`` switch blocks off for the ablation study.
    The encoder, vectorizer and scaler are fit in ``fit`` only.
    """

    def __init__(
        self,
        cat_cols: Optional[List[str]] = None,
        text_col: str = "full_text",
        max_features: int = 25000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 3,
        C: float = 2.0,
        stop_words: Optional[str] = "english",
        use_metadata: bool = True,
        use_lexicon: bool = True,
    ) -> None:
        self.cat_cols = list(cat_cols or DEFAULT_CAT_COLS)
        assert_no_task1_leakage([*self.cat_cols, text_col])
        self.text_col = text_col
        self.use_metadata = use_metadata
        self.use_lexicon = use_lexicon
        self.encoder = OneHotEncoder(handle_unknown="ignore")
        self.vectorizer = make_tfidf_vectorizer(max_features, ngram_range, min_df, stop_words)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, tol=SOLVER_TOL, max_iter=MAX_ITER)

    @property
    def feature_columns(self) -> List[str]:
        return [*(self.cat_cols if self.use_metadata else []), self.text_col]

    def _build_features(self, df: pd.DataFrame, fit: bool) -> csr_matrix:
        X_df = task1_inputs(df, self.feature_columns)
        texts = X_df[self.text_col].fillna("")
        blocks = []
        if self.use_metadata:
            cat = X_df[self.cat_cols]
            blocks.append(self.encoder.fit_transform(cat) if fit else self.encoder.transform(cat))
        blocks.append(self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts))
        if self.use_lexicon:
            dom = extract_domain_features(X_df, self.text_col)
            dom = self.scaler.fit_transform(dom) if fit else self.scaler.transform(dom)
            blocks.append(csr_matrix(dom))
        return hstack(blocks).tocsr()

    def fit(self, df: pd.DataFrame, target_col: str = "recommended") -> "HybridRecommendationClassifier":
        X = self._build_features(df, fit=True)
        self.clf.fit(X, df[target_col].to_numpy())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_features(df, fit=False)
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)

    def feature_weights(self) -> Dict[str, pd.DataFrame]:
        """Fitted log-odds weights split back into metadata / n-gram / domain blocks."""
        coef = self.clf.coef_[0]
        out: Dict[str, pd.DataFrame] = {}
        offset = 0
        if self.use_metadata:
            names = self.encoder.get_feature_names_out(self.cat_cols)
            out["metadata"] = pd.DataFrame({"feature": names, "weight": coef[: len(names)]})
            offset = len(names)
        vocab = self.vectorizer.get_feature_names_out()
        out["ngram"] = pd.DataFrame({"term": vocab, "weight": coef[offset : offset + len(vocab)]})
        offset += len(vocab)
        if self.use_lexicon:
            out["domain"] = pd.DataFrame({"feature": DOMAIN_FEATURE_NAMES, "weight": coef[offset:]})
        return out


class AirlineSegmentLatentFactor:
    """
    CSE 158/258 regularized bias + latent-factor model for (airline, segment) pairs:
        p(y=1 | a, s) = sigmoid(alpha + b_a + b_s + gamma_a^T gamma_s)
    where segment s is `cabin_type | traveller_type`.

    SGD minimises, over training reviews i,
        sum_i [ logloss_i + reg/2 * (b_a^2 + b_s^2 + |gamma_a|^2 + |gamma_s|^2) ]
    so the penalty on a parameter grows with the number of reviews that touch it.
    alpha is not penalised. ``n_factors=0`` gives the pure bias model.
    """

    feature_columns: List[str] = ["airline", "cabin_type", "traveller_type"]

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
        rng = np.random.default_rng(self.seed)
        X = task1_inputs(df, self.feature_columns)
        airlines = X["airline"].astype(str).tolist()
        segs = self._make_segment(X).tolist()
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
                score = min(20.0, max(-20.0, score))
                pred = 1.0 / (1.0 + np.exp(-score))
                err = pred - y[idx]  # d(logloss)/d(score)

                self.alpha -= self.lr * err
                self.b_a[ai] -= self.lr * (err + self.reg * self.b_a[ai])
                self.b_s[si] -= self.lr * (err + self.reg * self.b_s[si])

                p_old = self.P[ai].copy()
                self.P[ai] -= self.lr * (err * self.Q[si] + self.reg * self.P[ai])
                self.Q[si] -= self.lr * (err * p_old + self.reg * self.Q[si])

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = task1_inputs(df, self.feature_columns)
        segs = self._make_segment(X).tolist()
        probs = np.zeros(len(X), dtype=float)
        for i, (a, s) in enumerate(zip(X["airline"].astype(str), segs)):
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


# ---------------------------------------------------------------------------
# Task 2: sub-rating association analysis (uses rating columns by design)
# ---------------------------------------------------------------------------


def _valid_subratings(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Sub-ratings on the 1-5 scale; 0 and anything else off-scale counts as missing."""
    values = df[cols].astype(float)
    return values.where((values >= 1) & (values <= 5))


class SubratingPreprocessor:
    """Median imputation + ``<col>_missing`` indicators + standardisation."""

    def __init__(self, cols: Optional[List[str]] = None, missing_indicators: bool = True) -> None:
        self.cols = list(cols or SUBRATING_COLS)
        self.missing_indicators = missing_indicators
        self.medians_: pd.Series = pd.Series(dtype=float)
        self.scaler = StandardScaler()

    @property
    def feature_names(self) -> List[str]:
        extra = [f"{c}_missing" for c in self.cols] if self.missing_indicators else []
        return [*self.cols, *extra]

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        values = _valid_subratings(df, self.cols)
        parts = [values.fillna(self.medians_).to_numpy(dtype=float)]
        if self.missing_indicators:
            parts.append(values.isna().to_numpy(dtype=float))
        return np.column_stack(parts)

    def fit(self, df: pd.DataFrame) -> "SubratingPreprocessor":
        # A column that is entirely missing falls back to the scale midpoint.
        self.medians_ = _valid_subratings(df, self.cols).median().fillna(3.0)
        self.scaler.fit(self._matrix(df))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._matrix(df))


def _is_binary(target: pd.Series) -> bool:
    return set(pd.unique(target.dropna())) <= {0, 1}


class SubratingDriverModel:
    """Standardised L2 logistic (binary target) or Ridge (rating target) on sub-ratings.

    Task 2 only. Rows with a missing target are dropped; sub-rating gaps are imputed
    and flagged, never dropped.
    """

    def __init__(
        self,
        target_col: str = "recommended",
        cols: Optional[List[str]] = None,
        missing_indicators: bool = True,
        C: float = 1.0,
        ridge_alpha: float = 1.0,
        preprocessor: Optional[SubratingPreprocessor] = None,
    ) -> None:
        self.target_col = target_col
        self.cols = list(cols or SUBRATING_COLS)
        self.missing_indicators = missing_indicators
        self.C = C
        self.ridge_alpha = ridge_alpha
        self._shared_preprocessor = preprocessor
        self.preprocessor: Optional[SubratingPreprocessor] = preprocessor
        self.is_classifier = True
        self.model = None

    def fit(self, df: pd.DataFrame) -> "SubratingDriverModel":
        valid = df.dropna(subset=[self.target_col])
        if self._shared_preprocessor is None:
            self.preprocessor = SubratingPreprocessor(self.cols, self.missing_indicators).fit(valid)
        y = valid[self.target_col].to_numpy(dtype=float)
        self.is_classifier = _is_binary(valid[self.target_col])
        X = self.preprocessor.transform(valid)
        if self.is_classifier:
            self.model = LogisticRegression(C=self.C, tol=SOLVER_TOL, max_iter=MAX_ITER).fit(X, y.astype(int))
        else:
            self.model = Ridge(alpha=self.ridge_alpha).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of recommendation, or the predicted rating."""
        X = self.preprocessor.transform(df)
        if self.is_classifier:
            return self.model.predict_proba(X)[:, 1]
        return np.clip(self.model.predict(X), 1.0, 10.0)

    @property
    def coefficients(self) -> Dict[str, float]:
        coef = np.ravel(self.model.coef_)
        return {name: float(v) for name, v in zip(self.preprocessor.feature_names, coef)}


def _driver_groups(df: pd.DataFrame, group_col: Optional[str], groups: Optional[List[str]]):
    if group_col is None:
        yield "All Reviews", df
        return
    for value, sub in df.groupby(group_col):
        if groups is None or value in groups:
            yield str(value), sub


def analyze_subrating_drivers(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    min_group_size: int = 50,
    target_col: str = "recommended",
    missing_indicators: bool = True,
    pooled_scaling: bool = True,
    C: float = 1.0,
    ridge_alpha: float = 1.0,
    groups: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Task 2 diagnostic helper: standardized sub-rating coefficients, overall or per segment.

    A binary ``target_col`` gets L2 logistic regression (coefficients in log-odds per
    standard deviation); a rating target gets Ridge (rating points per standard
    deviation). With ``pooled_scaling`` the medians and standard deviations come from
    all rows, so a "standard deviation" means the same thing in every segment.

    Coefficients are conditional associations between correlated ratings, not effects.
    """
    if not any(c in df.columns for c in SUBRATING_COLS):
        raise ValueError("No sub-rating columns found in DataFrame.")
    cols = [c for c in SUBRATING_COLS if c in df.columns]
    valid = df.dropna(subset=[target_col])
    shared = SubratingPreprocessor(cols, missing_indicators).fit(valid) if pooled_scaling else None
    binary = _is_binary(valid[target_col])

    rows: List[Dict[str, float]] = []
    for label, sub in _driver_groups(valid, group_col, groups):
        if len(sub) < min_group_size or (binary and sub[target_col].nunique() < 2):
            continue
        model = SubratingDriverModel(
            target_col, cols, missing_indicators, C=C, ridge_alpha=ridge_alpha, preprocessor=shared
        ).fit(sub)
        rows.append({"segment": label, "n_samples": float(len(sub)), **model.coefficients})

    return pd.DataFrame(rows)


def bootstrap_driver_coefficients(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    target_col: str = "recommended",
    groups: Optional[List[str]] = None,
    n_boot: int = 200,
    seed: int = 42,
    min_group_size: int = 50,
    missing_indicators: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Percentile 95% intervals for the driver coefficients.

    Reviews are resampled within each segment; the pooled preprocessing stays fixed.
    Returns a long summary table and the raw draws (one frame per segment) so that
    segment contrasts can be computed.
    """
    cols = [c for c in SUBRATING_COLS if c in df.columns]
    valid = df.dropna(subset=[target_col])
    shared = SubratingPreprocessor(cols, missing_indicators).fit(valid)
    rng = np.random.default_rng(seed)
    binary = _is_binary(valid[target_col])

    summary, draws = [], {}
    for label, sub in _driver_groups(valid, group_col, groups):
        if len(sub) < min_group_size or (binary and sub[target_col].nunique() < 2):
            continue

        def _fit(frame: pd.DataFrame) -> Dict[str, float]:
            return SubratingDriverModel(
                target_col, cols, missing_indicators, preprocessor=shared
            ).fit(frame).coefficients

        point = _fit(sub)
        boot_rows = []
        while len(boot_rows) < n_boot:
            sample = sub.iloc[rng.integers(0, len(sub), len(sub))]
            if binary and sample[target_col].nunique() < 2:
                continue
            boot_rows.append(_fit(sample))
        boot = pd.DataFrame(boot_rows)
        draws[label] = boot
        low, high = boot.quantile(0.025), boot.quantile(0.975)
        for feature, coef in point.items():
            summary.append(
                {
                    "segment": label,
                    "n_samples": len(sub),
                    "feature": feature,
                    "coef": coef,
                    "ci_low": float(low[feature]),
                    "ci_high": float(high[feature]),
                }
            )
    return pd.DataFrame(summary), draws


def driver_segment_contrast(
    draws: Dict[str, pd.DataFrame],
    segment_a: str,
    segment_b: str,
    features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Bootstrap interval for ``coef(segment_a) - coef(segment_b)`` per sub-rating."""
    features = features or [f for f in SUBRATING_COLS if f in draws[segment_a].columns]
    diff = draws[segment_a][features].reset_index(drop=True) - draws[segment_b][features].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "feature": features,
            "mean_difference": diff.mean().to_numpy(),
            "ci_low": diff.quantile(0.025).to_numpy(),
            "ci_high": diff.quantile(0.975).to_numpy(),
        }
    )
    out["excludes_zero"] = (out["ci_low"] > 0) | (out["ci_high"] < 0)
    return out


def subrating_predictive_contribution(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "recommended",
) -> pd.DataFrame:
    """Held-out contribution of each sub-rating: alone, and when removed from the full model.

    ``alone`` is ROC-AUC (binary) or Pearson r (rating) over test reviews that filled
    the field in. ``loss_increase_if_dropped`` is the rise in test log loss / RMSE
    after refitting without that field and its missingness flag.
    """
    cols = [c for c in SUBRATING_COLS if c in train_df.columns]
    test = test_df.dropna(subset=[target_col])
    y = test[target_col].to_numpy(dtype=float)
    binary = _is_binary(test[target_col])

    def _loss(columns: List[str]) -> float:
        pred = SubratingDriverModel(target_col, columns).fit(train_df).predict(test)
        if binary:
            return float(log_loss(y.astype(int), pred, labels=[0, 1]))
        return float(root_mean_squared_error(y, pred))

    full = _loss(cols)
    values = _valid_subratings(test, cols)
    rows = []
    for col in cols:
        present = values[col].notna().to_numpy()
        if binary:
            alone = float(roc_auc_score(y[present].astype(int), values[col].to_numpy()[present]))
        else:
            alone = float(np.corrcoef(y[present], values[col].to_numpy()[present])[0, 1])
        rows.append(
            {
                "subrating": col,
                "test_coverage": float(present.mean()),
                ("auc_alone" if binary else "pearson_r_alone"): alone,
                "loss_increase_if_dropped": _loss([c for c in cols if c != col]) - full,
            }
        )
    return pd.DataFrame(rows).sort_values("loss_increase_if_dropped", ascending=False).reset_index(drop=True)

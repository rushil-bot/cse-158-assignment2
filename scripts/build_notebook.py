"""
Build the complete, documented 5-section CSE 158 Assignment 2 research notebook
at notebooks/workbook.ipynb, preserving all valid original groupmate EDA
and adding full audit fixes, temporal evaluation, ablation with bootstrap CIs,
calibration, error analysis, subgroup checks, recommendation-language masking,
and verified related work.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "workbook.ipynb"


def md_cell(text: str) -> dict:
    return {
        "id": f"md-{len(cells)}",
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    return {
        "id": f"code-{len(cells)}",
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.strip("\n").splitlines(keepends=True),
    }


cells = []

# ==============================================================================
# TITLE & OVERVIEW
# ==============================================================================
cells.append(md_cell(r"""
# CSE 158 / 258 Assignment 2: What Actually Drives Airline Recommendations?

**Dataset:** Kaggle Airline Reviews (`juhibhojani/airline-reviews`, scraped from `airlinequality.com`)  
**Repository Structure:** Modular source code in `src/` (`data_loader.py`, `baselines.py`, `models.py`, `evaluate.py`), structured experiment outputs in `models/`, and saved figures in `figures/`.

### Organization (Aligned to the 5 Required Assignment Sections)
1. **Section 1 — Predictive Task Identification & Experimental Validity:** Rating-excluded retrospective recommendation classification (`recommended`), secondary `overall_rating` regression, leakage safeguards & remaining limitations, baselines, and validation protocols.
2. **Section 2 — Exploratory Data Analysis, Collection & Pre-processing:** Data provenance, sampling cap bias, structured era missingness, bimodal rating skew, and deduplication audit fixes (`23,171 → 23,046`).
3. **Section 3 — Modeling Formulation, Complexity & Validation Tuning:** Mathematical objectives, complexity/interpretability tradeoffs, validation-only hyperparameter tuning, and matched feature-budget training across Stratified and Temporal splits.
4. **Section 4 — Comprehensive Evaluation, Ablations & Research Contributions:**
   - **4A.** Multi-metric Stratified vs. Chronological Temporal evaluation + `overall_rating` regression
   - **4B.** Controlled Feature Ablation Study with 1,000-sample paired bootstrap 95% CIs
   - **4C.** Error Analysis (confusion matrix, error themes, FP/FN case studies) & Probability Calibration (Platt & Isotonic fitted on `val_df`)
   - **4D.** Subgroup Reliability (`cabin_type`, `traveller_type`, `verified`, era, airline volume, sub-rating completeness)
   - **4E.** Creative Contribution — *Recommendation-Language Masking Robustness Experiment*
   - **4F.** Task 2 Diagnostic Driver Analysis — *What Actually Drives Airline Recommendations?*
5. **Section 5 — Discussion of Related Work:** Verified literature synthesis connecting multi-aspect review modeling and airline satisfaction research to our empirical results.
"""))

cells.append(code_cell("""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore', category=FutureWarning)

ROOT = Path('..').resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    SUBRATING_COLS,
    METADATA_COLS,
    TASK1_LEAKAGE_COLS,
    assert_no_task1_leakage,
    select_task1_dataframe,
    find_dataset_csv,
    load_airline_reviews_dataset,
    make_splits,
    make_synthetic_airline_reviews,
    mask_recommendation_language,
)
from src.baselines import (
    MajorityBaseline,
    AirlineRateBaseline,
    MetadataBiasClassifier,
    TfidfTextClassifier,
    TfidfRatingRegressor,
)
from src.models import (
    DOMAIN_LEXICONS,
    AirlineSegmentLatentFactor,
    HybridRecommendationClassifier,
    analyze_subrating_drivers,
    analyze_subrating_bivariate,
    extract_domain_features,
    get_domain_feature_names,
)
from src.evaluate import (
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_by_segment,
    extract_top_text_features,
    fit_platt_calibrator,
    fit_isotonic_calibrator,
    paired_bootstrap_ci,
    plot_eda_airlines,
    plot_eda_missingness_and_ratings,
    plot_eda_segments,
    plot_eda_temporal_and_length,
    plot_model_comparison,
    plot_roc_curves,
    plot_temporal_generalization,
    plot_ablation_results,
    plot_confusion_and_calibration,
    plot_robustness_masking,
    plot_subgroup_reliability,
    plot_subrating_drivers,
)

FIG_DIR = ROOT / 'figures'
MODELS_DIR = ROOT / 'models'
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams['figure.dpi'] = 120
"""))

# ==============================================================================
# SECTION 1: PREDICTIVE TASK
# ==============================================================================
cells.append(md_cell(r"""
---
## Section 1: Predictive Task Identification & Experimental Validity

### 1.1 Exact Problem Framing (Retrospective Review Classification + Driver Attribution)
We study two deliberately separated tasks over airline customer reviews:
1. **Primary Predictive Task — Rating-Excluded Retrospective Recommendation Prediction (`recommended` $\in \{0, 1\}$):**
   - **Inputs:** Review text (`review_title + review_text`) and flight context metadata (`airline`, `cabin_type`, `traveller_type`, `verified`).
   - **Important Validity Clarification:** Because the passenger's written review text is observed, this is a **retrospective text-and-context classification task**—NOT pre-flight satisfaction forecasting before travel occurs. It evaluates how accurately written review language and flight context predict the passenger's recommendation label without using their numerical scores.
   - **Rating-Exclusion Boundary:** `overall_rating` (1–9 in this CSV) and all 7 numeric sub-ratings (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) are **strictly excluded** from Task 1 (`select_task1_dataframe()` and `assert_no_task1_leakage()`), because passengers submit them on the same post-flight review form.
2. **Secondary Tasks — Rating Regression & Diagnostic Driver Attribution:**
   - **Text-to-Rating Regression (`overall_rating` $\in [1, 9]$):** Predict overall numeric rating from review text via TF-IDF + Ridge Regression (`TfidfRatingRegressor`, predictions clipped to the observed `[1, 9]` scale), evaluated with RMSE, MAE, and $R^2$ against a training-mean baseline.
   - **Diagnostic Sub-Rating Attribution (Task 2):** Fit standardized L2 Logistic Regression (with missingness indicators) and bivariate correlations over the 7 sub-ratings across `cabin_type` and `traveller_type` to quantify which service dimensions are most strongly *associated* with recommendation. Task 1 excludes sub-ratings to prevent post-hoc score leakage, whereas Task 2 uses them intentionally as diagnostic correlates.

### 1.2 Evaluation Protocol, Baselines, and Validity Checks
- **Two Complementary Splits (Exploratory Evaluation Context):**
  - *Stratified Random Split (65% / 15% / 20%)* preserves class balance (`33.8%` positive) to measure in-distribution discrimination.
  - *Chronological Temporal Split (65% / 15% / 20%)* trains on older reviews, tunes/calibrates on intermediate reviews, and tests on the newest reviews to examine **out-of-time behavior** under shifting priors and carrier composition.
  - *Exploratory vs. Confirmatory Scope:* All model weights, TF-IDF vocabularies, hyperparameters, and calibrators are fit strictly on `train_df` / `val_df` (never `test_df`). However, because successive audit fixes and diagnostic analyses (such as subgroup checks, error inspection, and masking follow-ups) were informed by observed test-set findings, the overall held-out evaluation is **exploratory** rather than an untouched, pre-registered confirmatory holdout.
- **Course-Grounded Baselines (CSE 158/258):** `MajorityBaseline`, Bayes-smoothed `AirlineRateBaseline`, `MetadataBiasClassifier` (One-Hot + L2 Logistic Regression), `AirlineSegmentLatentFactor` (regularized bias + latent factor interaction model), and `TfidfTextClassifier` (unigrams + bigrams + L2 Logistic Regression), compared against our `HybridRecommendationClassifier` (Metadata + TF-IDF + Aviation Domain Lexicon).
- **Leakage Audits & Remaining Scope Boundaries:**
  1. *Tested & mitigated:* Stripped `overall_rating` and all 7 sub-ratings from the DataFrames actually passed into Task 1 classifiers via `select_task1_dataframe(..., include_target=True)` and enforced `assert_no_task1_leakage()` inside every Task 1 `.fit()` method; stripped `"Trip Verified |"` / `"Not Verified |"` prefixes from `review_text`; deduplicated across both `(airline, full_text)` and `(airline, review_text)` yielding `0` cross-split body overlap; fit vectorizers, encoders, scalers, and airline priors strictly on `train_df`; fit hyperparameters and calibrators strictly on `val_df`.
  2. *Remaining limitations:* Row-count chronological splitting divides reviews posted on the two boundary dates (`2022-06-29` and `2023-02-15`); narrow phrase masking (`Section 4E`) leaves some non-template `"recommend"` phrases; and Task 2 diagnostic coefficients are descriptive observational associations fit on the full corpus (verified against train-only fits).
"""))

# ==============================================================================
# SECTION 2: EDA & PREPROCESSING
# ==============================================================================
cells.append(md_cell(r"""
---
## Section 2: Exploratory Data Analysis, Collection & Pre-processing

### 2.1 Data Origin, Scale, and Sampling Artifacts
- **Source:** Kaggle **Airline Reviews** (`juhibhojani/airline-reviews`, `Airline_review.csv`), scraped from `airlinequality.com` (Skytrax).
- **Scale & Span:** `23,171` raw rows across `497` airlines, `13,327` routes, and `1,024` aircraft, with `Review Date` spanning `2002-01-06` to `2023-07-27`.
- **Sampling Cap & Negative Selection Skew:** Many carriers are capped at `100` reviews in the scrape (`155` raw / `152` deduplicated airlines have exactly `100` reviews; none exceed `100`). Self-selection skews the corpus toward dissatisfaction: **`66.2%` not recommended vs. `33.8%` recommended**, with a sharply bimodal `Overall_Rating` (`11,584` reviews—`51.9%` of the `22,298` valid rated rows—score `1/9`).

### 2.2 Pre-processing & Data Audit Fixes
1. **Dataset Discovery Fallback:** `find_dataset_csv()` checks `dataset/` first and falls back to `Airline_review.csv` at the repository root.
2. **Duplicate Body Leakage Fix:** The original `(airline, full_text)` deduplication (`23,171 → 23,049`) left `3` pairs with **identical `review_text`** and differing `review_title` (`2` pairs crossed stratified train/test and `1` crossed temporal train/val). Extending `load_airline_reviews_dataset()` to also deduplicate on `["airline", "review_text"]` yields **`23,046` unique `(airline, review_text)` rows** with **zero exact or punctuation-normalized `review_text` overlap** across stratified train/test (though 2 normalized near-duplicate pairs remain within the corpus and fuzzy paraphrased duplicates are not separately filtered).
3. **Verification Prefix Stripping:** `Verified` is mapped to `verified` / `not_verified`, and regex cleaning strips residual `"Trip Verified |"` / `"Not Verified |"` prefixes from `Review` so boilerplate status tags do not leak into TF-IDF weights.
4. **Date Completeness:** `Review Date` (with ordinal suffixes `1st`/`2nd`/`3rd` stripped) has **`0` missing values**, whereas `Date Flown` has **`3,754` missing values** (`16.2%`). Thus `Review Date` (`date_parsed`) provides complete chronological coverage. `Overall_Rating` `'n'` entries (`748` rows) are coerced to `NaN`.
"""))

cells.append(code_cell("""
csv_path = find_dataset_csv(ROOT / 'dataset')
if csv_path is not None:
    print('Loading real dataset:', csv_path)
    raw_df = pd.read_csv(csv_path, low_memory=False)
    df = load_airline_reviews_dataset(csv_path, deduplicate=True, deduplicate_review_text=True)
else:
    print('No CSV found — using synthetic fallback.')
    raw_df = pd.DataFrame()
    df = make_synthetic_airline_reviews(n_samples=1500, seed=42)

summary_tbl = pd.DataFrame({
    'Metric': [
        'Raw CSV Rows',
        'Deduplicated Rows (airline + full_text + review_text)',
        'Unique Airlines / Routes / Aircraft',
        'Review Date Range (0 missing)',
        'Date Flown Missing Count',
        'Recommended = 1 Rate',
        'Valid Overall_Rating (1–9)',
        'Missing Overall_Rating ("n" -> NaN)',
    ],
    'Value': [
        f"{len(raw_df):,}" if not raw_df.empty else "N/A",
        f"{len(df):,}",
        f"{df['airline'].nunique():,} / {df['route'].nunique():,} / {df['aircraft'].nunique():,}",
        f"{df['date_parsed'].min().date()} to {df['date_parsed'].max().date()}",
        f"{int(raw_df['Date Flown'].isna().sum()):,}" if 'Date Flown' in raw_df.columns else "N/A",
        f"{df['recommended'].mean():.2%} ({int(df['recommended'].sum()):,} / {len(df):,})",
        f"{int(df['overall_rating'].notna().sum()):,}",
        f"{int(df['overall_rating'].isna().sum()):,}",
    ]
})
display(summary_tbl)
df[['airline', 'cabin_type', 'traveller_type', 'verified', 'date_parsed', 'overall_rating', 'recommended', 'review_title']].head(3)
"""))

cells.append(code_cell("""
# Structured missingness by review era, segment prevalence, and review word-length stats
periods = pd.cut(df['year'], bins=[2000, 2015, 2019, 2025], labels=['2002–2015', '2016–2019', '2020–2023'])
miss_by_era = df.assign(period=periods).groupby('period', observed=False)[SUBRATING_COLS].apply(
    lambda g: (g.isna().mean() * 100).round(1)
)
miss_overall = (df[SUBRATING_COLS].isna().mean() * 100).round(1).rename('Overall %')
print('Sub-Rating Missingness (%) by Review Era:')
display(pd.concat([miss_by_era.T, miss_overall], axis=1))

for col in ['cabin_type', 'traveller_type', 'verified']:
    display(df.groupby(col)['recommended'].agg(['count', 'mean']).sort_values('count', ascending=False))

word_stats = df.assign(word_count=df['full_text'].str.split().str.len()).groupby('recommended')['word_count'].describe()[['count', 'mean', '50%', '75%', 'max']]
print('Review Word Count by Recommendation Class:')
display(word_stats)
"""))

cells.append(code_cell("""
# Top & bottom 15 airlines (n >= 30 reviews) and 4 canonical EDA figures
air_stats = df.groupby('airline')['recommended'].agg(['count', 'mean'])
air30 = air_stats[air_stats['count'] >= 30].sort_values('mean', ascending=False)
print(f'Airlines with >= 30 reviews: {len(air30)} / {len(air_stats)} | Airlines capped at 100: {int((air_stats["count"] == 100).sum())}')

plot_eda_airlines(df, min_reviews=30, top_k=15, save_path=FIG_DIR / 'eda_airlines_top_bottom.png')
plt.show()
plot_eda_segments(df, save_path=FIG_DIR / 'eda_segments_verified.png')
plt.show()
plot_eda_missingness_and_ratings(df, SUBRATING_COLS, save_path=FIG_DIR / 'eda_missingness_and_ratings.png')
plt.show()
plot_eda_temporal_and_length(df, save_path=FIG_DIR / 'eda_temporal_drift_and_length.png')
plt.show()
"""))

cells.append(md_cell(r"""
**EDA Takeaways:**
- **Era-Structured Missingness:** `wifi_connectivity` (`97.5%` missing in 2002–2015 vs. `63.4%` in 2020–2023) and `ground_service` (`82.4%` vs. `8.0%`) reflect evolving Skytrax survey forms rather than random omissions. Notably, `Unknown` cabin reviews (`n=988`, median year `2008`) are `95.7%–99.7%` missing across sub-ratings and only `3.2%` recommended.
- **Temporal Drift:** Positive recommendation rates decline from `53.3%` in 2015 to `24.0%–24.7%` in 2022–2023, consistent with the lower `23.8%` positive rate observed in the chronological temporal test slice.
- **Length Asymmetry:** Dissatisfied passengers write noticeably longer reviews (median `118` words vs. `86` words for positive reviews).
"""))

# ==============================================================================
# SECTION 3: MODELING
# ==============================================================================
cells.append(md_cell(r"""
---
## Section 3: Modeling Formulation, Complexity & Validation Tuning

### 3.1 Mathematical Problem Formulations (CSE 158/258)
1. **L2-Regularized Logistic Regression (`MetadataBiasClassifier`, `TfidfTextClassifier`, `HybridRecommendationClassifier`):**
   $$\min_{w, b} \sum_{i=1}^{N} \log\Big(1 + \exp\big(-y_i' (w^\top x_i + b)\big)\Big) + \frac{1}{2C}\|w\|_2^2, \quad y_i' \in \{-1, +1\}$$
   - `MetadataBiasClassifier`: One-hot context (`487` features on Stratified Train, `458` on Temporal Train across `airline`, `cabin_type`, `traveller_type`, `verified`; `route` and `aircraft` are kept in the canonical schema for EDA/extensions rather than this baseline).
   - `TfidfTextClassifier`: Sublinear TF-IDF unigrams + bigrams ($d \le 20{,}000$, `min_df=3`, `stop_words='english'`). *Representation limitation:* scikit-learn's built-in English stop-word list removes important negation words such as `"not"`, `"no"`, and `"never"`, which weakens negation sensitivity in bag-of-words n-grams.
   - `HybridRecommendationClassifier`: Sparse concatenation $[X_{\text{meta}},\; X_{\text{tfidf}},\; X_{\text{domain}}]$, where $X_{\text{domain}} \in \mathbb{R}^8$ comprises 3 standardized length/punctuation features (`log_char_len`, `log_word_len`, `exclamation_count`) and 5 aviation pain-point lexicon counts (`delay/cancel`, `baggage`, `seat/legroom`, `crew_service`, `fees/refund`).
2. **Bayes-Smoothed Popularity (`AirlineRateBaseline`):** $\hat{p}_a = \frac{\sum_{i \in a} y_i + m \bar{y}}{n_a + m}$ where $m$ is tuned on `val_df`.
3. **Regularized Bias + Latent Factor Model (`AirlineSegmentLatentFactor`):**
   $$\hat{p}_{a,s} = \sigma(\alpha + b_a + b_s + \gamma_a^\top \gamma_s), \quad s = \text{cabin\_type} \,|\, \text{traveller\_type}$$
   trained via SGD with L2 penalty $\lambda$ over observed `(airline, segment)` interactions.
4. **Ridge Regression for `overall_rating` (`TfidfRatingRegressor`):**
   $$\min_{w, b} \sum_{i=1}^{N} (r_i - w^\top x_i - b)^2 + \alpha \|w\|_2^2$$

### 3.2 Modeling Tradeoffs & Validation Policy
- **Complexity & Efficiency:** Linear/sparse models over 20,000 TF-IDF features train in **~1.4–3.1 seconds** on 15k reviews and provide direct coefficient interpretability. SGD latent factor training scales linearly in epochs $\times N$ (`~2.3–2.5s`), while metadata-only one-hot LR trains in `<=0.04s`.
- **Fair Feature Budget & Validation Tuning:** Unlike the initial draft (where TF-IDF used `20,000` features and Hybrid used `25,000`), we fix `max_features=20,000, min_df=3` across all text models and select regularization/smoothing hyperparameters (`C`, `smoothing`, `n_factors`, `reg`, `alpha`) **strictly on `val_df`** separately for the Stratified and Temporal splits. Note that the row-count chronological split shares two exact boundary dates across adjacent partitions (`2022-06-29`: `6` train / `1` val; `2023-02-15`: `9` val / `3` test).
"""))

cells.append(code_cell("""
# Create both canonical splits and verify zero review_text overlap across splits
train_s, val_s, test_s = make_splits(df, strategy='stratified', seed=42)
train_t, val_t, test_t = make_splits(df, strategy='temporal', seed=42)

# Stripped rating-excluded DataFrames actually passed into all Task 1 classifiers
train_s_t1 = select_task1_dataframe(train_s, include_target=True)
val_s_t1 = select_task1_dataframe(val_s, include_target=True)
test_s_t1 = select_task1_dataframe(test_s, include_target=True)
train_t_t1 = select_task1_dataframe(train_t, include_target=True)
val_t_t1 = select_task1_dataframe(val_t, include_target=True)
test_t_t1 = select_task1_dataframe(test_t, include_target=True)

assert len(set(train_s_t1['review_text']) & set(test_s_t1['review_text'])) == 0
assert len(set(train_s_t1['review_text']) & set(val_s_t1['review_text'])) == 0
assert len(set(train_t_t1['review_text']) & set(test_t_t1['review_text'])) == 0
assert_no_task1_leakage(train_s_t1.columns, allow_target=True)
assert_no_task1_leakage(select_task1_dataframe(train_s_t1).columns, allow_target=False)

split_summary = pd.DataFrame([
    {
        'Split': 'Stratified Train', 'N': len(train_s), 'Pos Rate': train_s['recommended'].mean(),
        'Date Min': str(train_s['date_parsed'].min().date()), 'Date Max': str(train_s['date_parsed'].max().date()),
    },
    {
        'Split': 'Stratified Val', 'N': len(val_s), 'Pos Rate': val_s['recommended'].mean(),
        'Date Min': str(val_s['date_parsed'].min().date()), 'Date Max': str(val_s['date_parsed'].max().date()),
    },
    {
        'Split': 'Stratified Test', 'N': len(test_s), 'Pos Rate': test_s['recommended'].mean(),
        'Date Min': str(test_s['date_parsed'].min().date()), 'Date Max': str(test_s['date_parsed'].max().date()),
    },
    {
        'Split': 'Temporal Train', 'N': len(train_t), 'Pos Rate': train_t['recommended'].mean(),
        'Date Min': str(train_t['date_parsed'].min().date()), 'Date Max': str(train_t['date_parsed'].max().date()),
    },
    {
        'Split': 'Temporal Val', 'N': len(val_t), 'Pos Rate': val_t['recommended'].mean(),
        'Date Min': str(val_t['date_parsed'].min().date()), 'Date Max': str(val_t['date_parsed'].max().date()),
    },
    {
        'Split': 'Temporal Test', 'N': len(test_t), 'Pos Rate': test_t['recommended'].mean(),
        'Date Min': str(test_t['date_parsed'].min().date()), 'Date Max': str(test_t['date_parsed'].max().date()),
    },
])
display(split_summary)
"""))

cells.append(code_cell("""
def tune_models_on_val(train_df, val_df, train_t1, val_t1):
    assert_no_task1_leakage(train_t1.columns, allow_target=True)
    assert_no_task1_leakage(val_t1.columns, allow_target=True)
    y_val = val_t1['recommended'].to_numpy()
    best = {}

    # AirlineRateBaseline smoothing
    best_s, best_ll = 10.0, float('inf')
    for s in [2.0, 5.0, 10.0, 20.0, 40.0]:
        ll = compute_classification_metrics(y_val, AirlineRateBaseline(smoothing=s).fit(train_t1).predict_proba(val_t1))['log_loss']
        if ll < best_ll:
            best_ll, best_s = ll, s
    best['Airline Rate'] = {'param': f'smoothing={best_s}', 'smoothing': best_s, 'val_score': best_ll, 'metric': 'log_loss'}

    # MetadataBiasClassifier C
    best_cm, best_aucm = 1.0, -1.0
    for c in [0.25, 0.5, 1.0, 2.0, 5.0]:
        auc = roc_auc_score(y_val, MetadataBiasClassifier(C=c).fit(train_t1).predict_proba(val_t1))
        if auc > best_aucm:
            best_aucm, best_cm = auc, c
    best['Metadata Bias (LR)'] = {'param': f'C={best_cm}', 'C': best_cm, 'val_score': best_aucm, 'metric': 'roc_auc'}

    # AirlineSegmentLatentFactor (n_factors, reg)
    best_lf, best_auclf = (8, 0.02), -1.0
    for k in [4, 8, 12]:
        for reg in [0.01, 0.02, 0.05]:
            auc = roc_auc_score(y_val, AirlineSegmentLatentFactor(n_factors=k, reg=reg, n_epochs=25, seed=42).fit(train_t1).predict_proba(val_t1))
            if auc > best_auclf:
                best_auclf, best_lf = auc, (k, reg)
    best['Airline-Segment LF'] = {'param': f'k={best_lf[0]}, reg={best_lf[1]}', 'n_factors': best_lf[0], 'reg': best_lf[1], 'val_score': best_auclf, 'metric': 'roc_auc'}

    # TF-IDF + LR C (matched 20k vocab)
    best_ct, best_auct = 2.0, -1.0
    for c in [0.5, 1.0, 2.0, 4.0]:
        auc = roc_auc_score(y_val, TfidfTextClassifier(max_features=20000, min_df=3, C=c).fit(train_t1).predict_proba(val_t1))
        if auc > best_auct:
            best_auct, best_ct = auc, c
    best['TF-IDF + LR'] = {'param': f'C={best_ct}', 'C': best_ct, 'val_score': best_auct, 'metric': 'roc_auc'}

    # Hybrid C (matched 20k vocab)
    best_ch, best_auch = 2.0, -1.0
    for c in [0.5, 1.0, 2.0, 4.0]:
        auc = roc_auc_score(y_val, HybridRecommendationClassifier(max_features=20000, min_df=3, C=c).fit(train_t1).predict_proba(val_t1))
        if auc > best_auch:
            best_auch, best_ch = auc, c
    best['Hybrid (Meta+TFIDF+Lex)'] = {'param': f'C={best_ch}', 'C': best_ch, 'val_score': best_auch, 'metric': 'roc_auc'}

    # Overall_Rating Ridge alpha (separate Task 2 rating regression)
    val_rated = val_df.dropna(subset=['overall_rating'])
    best_a, best_rmse = 2.0, float('inf')
    for a in [0.5, 1.0, 2.0, 5.0]:
        rm = TfidfRatingRegressor(max_features=20000, min_df=3, alpha=a).fit(train_df)
        rmse = compute_regression_metrics(val_rated['overall_rating'].to_numpy(), rm.predict(val_rated))['rmse']
        if rmse < best_rmse:
            best_rmse, best_a = rmse, a
    best['TF-IDF + Ridge (Rating)'] = {'param': f'alpha={best_a}', 'alpha': best_a, 'val_score': best_rmse, 'metric': 'rmse'}
    return best

tune_s = tune_models_on_val(train_s, val_s, train_s_t1, val_s_t1)
tune_t = tune_models_on_val(train_t, val_t, train_t_t1, val_t_t1)

tune_tbl = pd.DataFrame([
    {'Split': sp, 'Model': m, 'Selected Hyperparameters': v['param'], 'Validation Metric': v['metric'], 'Validation Score': round(v['val_score'], 4)}
    for sp, tdict in [('Stratified', tune_s), ('Temporal', tune_t)]
    for m, v in tdict.items()
])
display(tune_tbl)
"""))

# ==============================================================================
# SECTION 4A: EVALUATION & TEMPORAL GENERALIZATION
# ==============================================================================
cells.append(md_cell(r"""
---
## Section 4: Comprehensive Evaluation, Ablations & Research Contributions

### 4A. Comprehensive Model Comparison & Temporal Generalization (Exploratory Evaluation)
*(Note: As an iterative research audit, hyperparameter and model weights were fit strictly on `train`/`val`, while subsequent diagnostic slices and ablations were informed by observed test results rather than serving as a single-shot untouched confirmatory holdout.)*
Because `recommended=1` represents `33.8%` of stratified reviews and drops to **`23.8%`** in the chronological future test window (`2023-02-15` to `2023-07-27`), **Accuracy alone is misleading** (the Majority baseline already achieves `76.2%` accuracy on the temporal test set by predicting all `0`). We therefore report:
- **Threshold-free ranking metrics:** ROC-AUC and PR-AUC (Average Precision, sensitive to positive-class prevalence)
- **Thresholded metrics (`p >= 0.50`):** Accuracy, Balanced Accuracy, Precision, Recall, F1, and Macro-F1
- **Probability quality metrics:** Log Loss, Brier Score, and 10-bin Expected Calibration Error (ECE).
"""))

cells.append(code_cell("""
def fit_and_evaluate(train_t1, val_t1, test_t1, tuning, split_name):
    assert_no_task1_leakage(train_t1.columns, allow_target=True)
    assert_no_task1_leakage(val_t1.columns, allow_target=True)
    assert_no_task1_leakage(test_t1.columns, allow_target=True)
    models = {
        'Majority': MajorityBaseline(),
        'Airline Rate': AirlineRateBaseline(smoothing=tuning['Airline Rate']['smoothing']),
        'Metadata Bias (LR)': MetadataBiasClassifier(C=tuning['Metadata Bias (LR)']['C']),
        'Airline-Segment LF': AirlineSegmentLatentFactor(
            n_factors=tuning['Airline-Segment LF']['n_factors'],
            reg=tuning['Airline-Segment LF']['reg'],
            n_epochs=25, seed=42,
        ),
        'TF-IDF + LR': TfidfTextClassifier(max_features=20000, min_df=3, C=tuning['TF-IDF + LR']['C']),
        'Hybrid (Meta+TFIDF+Lex)': HybridRecommendationClassifier(max_features=20000, min_df=3, C=tuning['Hybrid (Meta+TFIDF+Lex)']['C']),
    }
    y_test = test_t1['recommended'].to_numpy()
    rows, val_probs, test_probs = [], {}, {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(train_t1)
        dt = time.perf_counter() - t0
        val_probs[name] = model.predict_proba(val_t1)
        tp = model.predict_proba(test_t1)
        test_probs[name] = tp
        m = compute_classification_metrics(y_test, tp)
        m.update({'model': name, 'train_time_sec': round(dt, 3)})
        rows.append(m)

    cols = ['model', 'roc_auc', 'pr_auc', 'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'log_loss', 'brier_score', 'ece', 'train_time_sec']
    res = pd.DataFrame(rows)[cols].sort_values('roc_auc', ascending=False).reset_index(drop=True)
    return res, models, val_probs, test_probs

strat_df, strat_models, strat_val_probs, strat_test_probs = fit_and_evaluate(train_s_t1, val_s_t1, test_s_t1, tune_s, 'stratified')
temp_df, temp_models, temp_val_probs, temp_test_probs = fit_and_evaluate(train_t_t1, val_t_t1, test_t_t1, tune_t, 'temporal')

print('=== Stratified Test Set Classification Results (n=4,610, pos=33.8%) ===')
display(strat_df.round(4))
print('=== Chronological Temporal Test Set Classification Results (n=4,609, pos=23.8%) ===')
display(temp_df.round(4))

# Overall Rating Regression (Task 2 Secondary Evaluation)
reg_rows = []
for sname, tr_x, te_x, tune_x in [('Stratified', train_s, test_s, tune_s), ('Temporal', train_t, test_t, tune_t)]:
    tr_v = tr_x.dropna(subset=['overall_rating'])
    te_v = te_x.dropna(subset=['overall_rating'])
    mean_pred = np.full(len(te_v), float(tr_v['overall_rating'].mean()))
    mm = compute_regression_metrics(te_v['overall_rating'].to_numpy(), mean_pred)
    mm.update({'Split': sname, 'Model': 'Mean Rating Baseline', 'N Test': len(te_v)})
    reg_rows.append(mm)
    rm = TfidfRatingRegressor(max_features=20000, min_df=3, alpha=tune_x['TF-IDF + Ridge (Rating)']['alpha']).fit(tr_x)
    rm_met = compute_regression_metrics(te_v['overall_rating'].to_numpy(), rm.predict(te_v))
    rm_met.update({'Split': sname, 'Model': 'TF-IDF + Ridge', 'N Test': len(te_v)})
    reg_rows.append(rm_met)

print('=== Secondary Regression Task: Predicting Overall_Rating (1–9, clipped to [1, 9]) ===')
display(pd.DataFrame(reg_rows)[['Split', 'Model', 'N Test', 'rmse', 'mae', 'r2']].round(4))

unseen_t = set(test_t_t1['airline']) - set(train_t_t1['airline'])
print(f"Temporal test airlines unseen in temporal train: {len(unseen_t)} airlines ({test_t_t1['airline'].isin(unseen_t).sum():,} / {len(test_t_t1):,} rows = {test_t_t1['airline'].isin(unseen_t).mean():.1%})")
t_ci_auc = paired_bootstrap_ci(test_t_t1['recommended'].to_numpy(), temp_test_probs['TF-IDF + LR'], temp_test_probs['Hybrid (Meta+TFIDF+Lex)'], roc_auc_score, n_boot=1000, seed=42)
print(f"Temporal TF-IDF vs. Hybrid Δ ROC-AUC: {t_ci_auc['diff']:+.4f} (95% review-level bootstrap CI [{t_ci_auc['ci_low']:+.4f}, {t_ci_auc['ci_high']:+.4f}])")
"""))

cells.append(code_cell("""
plot_model_comparison(strat_df, metric='roc_auc', save_path=FIG_DIR / 'model_comparison_roc_auc.png')
plt.show()
plot_roc_curves(test_s['recommended'].to_numpy(), strat_test_probs, save_path=FIG_DIR / 'roc_curves.png')
plt.show()
plot_temporal_generalization(
    strat_df,
    temp_df,
    save_path=FIG_DIR / 'temporal_vs_stratified.png',
    strat_pos_pct=float(test_s['recommended'].mean() * 100.0),
    temp_pos_pct=float(test_t['recommended'].mean() * 100.0),
)
plt.show()
"""))

cells.append(md_cell(r"""
**Interpretation — Metadata Degradation vs. Text Stability Across Time:**
- Under random stratified splitting, `Hybrid` (`ROC-AUC = 0.9736`, `PR-AUC = 0.9536`) outperforms `TF-IDF + LR` (`0.9639`, `0.9328`) by `+0.0097` ROC-AUC, and metadata-only models (`Airline Rate = 0.7374`, `Metadata Bias = 0.7802`, `Airline-Segment LF = 0.7815`) show substantial signal.
- Under **chronological temporal evaluation** (`2023-02-15` to `2023-07-27`), **all metadata-only baselines degrade sharply**: `Airline Rate` drops `0.7374 → 0.6015` (ECE `0.0125 → 0.1388`), `Metadata Bias` drops `0.7802 → 0.6160`, and `Airline-Segment LF` drops `0.7815 → 0.6373`.
- Several co-occurring factors are plausible contributors to this drop (rather than an isolated causal mechanism): (1) **carrier-composition shift under the 100-review cap**—`47` airlines accounting for **`2,793` of `4,609` temporal test reviews (`60.6%`)** never appear in `train_t`, leaving metadata models with only global priors for those carriers (vs. `8` unseen airlines / `9` rows in `test_s`); (2) **class-prevalence shift** from `38.8%` positive in `2002–2022` training to `23.8%` in `2023`; and (3) evolving carrier performance post-2020.
- Meanwhile, `TF-IDF + LR` (`ROC-AUC = 0.9712`, `PR-AUC = 0.9416`) and `Hybrid` (`0.9709`, `0.9388`) show no statistically detectable ROC-AUC difference under review-level paired bootstrap (`Δ ROC-AUC = +0.0003`, 95% CI `[-0.0013, +0.0018]`). Neither model is conclusively superior from a `0.0003` gap; rather, text-based features remain much more stable than static carrier priors across this temporal and carrier-composition shift.
"""))

# ==============================================================================
# SECTION 4B: ABLATION STUDY
# ==============================================================================
cells.append(md_cell(r"""
### 4B. Controlled Feature Ablation Study (with Paired Bootstrap 95% CIs)
To evaluate which feature blocks in `HybridRecommendationClassifier` contribute most in this exploratory evaluation, we run an 8-variant ablation using **identical stripped Task 1 splits**, **identical `max_features=20,000, min_df=3`**, and the **validation-selected `C` for Full Hybrid** (`C = 4.0` across all variants for controlled comparison, which accounts for the tiny `0.0003` difference between ablation `TF-IDF Only` at `C=4.0` and standalone `TF-IDF + LR` at its own tuned `C=2.0`), plus **1,000-sample review-level paired bootstrap 95% confidence intervals** on the identical held-out stratified test set. *Statistical scope note:* the paired bootstrap treats review observations as independent and does not account for potential within-airline clustering.
"""))

cells.append(code_cell("""
ablation_configs = [
    ('Full Hybrid (Meta + TF-IDF + Domain)', dict(use_metadata=True, use_tfidf=True, use_domain=True, domain_mode='all')),
    ('Without Domain (Meta + TF-IDF)', dict(use_metadata=True, use_tfidf=True, use_domain=False, domain_mode='all')),
    ('Without Metadata (TF-IDF + Domain)', dict(use_metadata=False, use_tfidf=True, use_domain=True, domain_mode='all')),
    ('TF-IDF Only', dict(use_metadata=False, use_tfidf=True, use_domain=False, domain_mode='all')),
    ('Without TF-IDF (Meta + Domain)', dict(use_metadata=True, use_tfidf=False, use_domain=True, domain_mode='all')),
    ('Metadata Only', dict(use_metadata=True, use_tfidf=False, use_domain=False, domain_mode='all')),
    ('Domain Only (Length + Lexicon)', dict(use_metadata=False, use_tfidf=False, use_domain=True, domain_mode='all')),
    ('Lexicon Only (5 Pain-Point Counts)', dict(use_metadata=False, use_tfidf=False, use_domain=True, domain_mode='lexicon_only')),
]

y_te_s = test_s_t1['recommended'].to_numpy()
ab_probs, ab_rows = {}, []
c_hyb = tune_s['Hybrid (Meta+TFIDF+Lex)']['C']

for label, kwargs in ablation_configs:
    t0 = time.perf_counter()
    m = HybridRecommendationClassifier(max_features=20000, min_df=3, C=c_hyb, **kwargs).fit(train_s_t1)
    dt = time.perf_counter() - t0
    p = m.predict_proba(test_s_t1)
    ab_probs[label] = p
    met = compute_classification_metrics(y_te_s, p)
    met['variant'] = label
    met['train_time_sec'] = round(dt, 3)
    ab_rows.append(met)

ab_df = pd.DataFrame(ab_rows)
full_p = ab_probs['Full Hybrid (Meta + TF-IDF + Domain)']
full_row = ab_df.iloc[0]
ab_df['delta_roc_auc'] = ab_df['roc_auc'] - float(full_row['roc_auc'])
ab_df['delta_pr_auc'] = ab_df['pr_auc'] - float(full_row['pr_auc'])
ab_df['delta_f1_macro'] = ab_df['f1_macro'] - float(full_row['f1_macro'])

ci_auc_lo, ci_auc_hi, ci_pr_lo, ci_pr_hi = [], [], [], []
for v in ab_df['variant']:
    if v.startswith('Full Hybrid'):
        ci_auc_lo.append(0.0); ci_auc_hi.append(0.0); ci_pr_lo.append(0.0); ci_pr_hi.append(0.0)
    else:
        ba = paired_bootstrap_ci(y_te_s, ab_probs[v], full_p, roc_auc_score, n_boot=1000, seed=42)
        bp = paired_bootstrap_ci(y_te_s, ab_probs[v], full_p, average_precision_score, n_boot=1000, seed=42)
        ci_auc_lo.append(ba['ci_low']); ci_auc_hi.append(ba['ci_high'])
        ci_pr_lo.append(bp['ci_low']); ci_pr_hi.append(bp['ci_high'])

ab_df['AUC 95% CI'] = [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(ci_auc_lo, ci_auc_hi)]
ab_df['PR-AUC 95% CI'] = [f"[{lo:+.4f}, {hi:+.4f}]" for lo, hi in zip(ci_pr_lo, ci_pr_hi)]

display(ab_df[['variant', 'accuracy', 'f1_macro', 'roc_auc', 'pr_auc', 'delta_roc_auc', 'AUC 95% CI', 'delta_pr_auc', 'PR-AUC 95% CI', 'train_time_sec']].round(4))
plot_ablation_results(ab_df, save_path=FIG_DIR / 'ablation_study.png')
plt.show()
"""))

cells.append(md_cell(r"""
**Key Ablation Takeaways:**
1. **Minimal Incremental Effect from Handcrafted Domain Features Above 20k TF-IDF:** Removing the 8 domain features (`Without Domain: Meta + TF-IDF`) yields `ROC-AUC = 0.9740` vs. `0.9736` (`Δ = +0.0004`, 95% CI `[-0.0003, +0.0010]` that includes zero). Rather than proving universal redundancy or equivalence, this small, non-significant difference indicates that adding these 8 lexicon/length features yields no statistically detectable ROC-AUC gain on top of 20k TF-IDF + Metadata in this dataset and regularization setting.
2. **Metadata Adds Complementary Signal on Stratified Splits — Not Temporal Splits:** Removing Metadata on the stratified split yields a statistically significant drop (`Δ ROC-AUC = -0.0102`, 95% CI `[-0.0134, -0.0071]`; `Δ PR-AUC = -0.0204`), because carrier identity and cabin priors help when test airlines match training. Under chronological temporal shift (`models/temporal_ablation_results.csv`), where `60.6%` of test reviews belong to airlines unseen in training, `TF-IDF Only` (`ROC-AUC = 0.9709`, `PR-AUC = 0.9417`) performs similarly to `Full Hybrid` (`0.9709`, `0.9388`; CI includes zero).
3. **Compact 8-Feature `Domain Only` Outperforms `Metadata Only` (`0.8103` vs. `0.7800` ROC-AUC):** Even though the 8 domain/length features do not measurably improve over 20k n-grams, just 5 pain-point counts + 3 length features carry more discriminative signal than 487 one-hot metadata columns.
"""))

# ==============================================================================
# SECTION 4C: ERROR ANALYSIS & CALIBRATION
# ==============================================================================
cells.append(md_cell(r"""
### 4C. Error Analysis & Probability Calibration
High discrimination (ROC-AUC `0.974`) does not automatically guarantee well-calibrated probabilities or error-free behavior on nuanced reviews. We inspect:
1. Confusion matrix and failure themes (`FP` vs. `FN` vs. `TP`/`TN`).
2. Representative misclassified excerpts with predicted probabilities and `overall_rating` context.
3. Uncalibrated probabilities vs. **validation-fitted Platt Scaling and Isotonic Calibration** (strictly fit on `val_df`, never `test_df`) using Brier Score and 10-bin Expected Calibration Error (ECE).
"""))

cells.append(code_cell("""
# Calibration comparison on Stratified and Temporal Test Sets
cal_rows = []
for sname, va_x, te_x, vp_map, tp_map in [
    ('Stratified', val_s, test_s, strat_val_probs, strat_test_probs),
    ('Temporal', val_t, test_t, temp_val_probs, temp_test_probs),
]:
    y_va = va_x['recommended'].to_numpy()
    y_te = te_x['recommended'].to_numpy()
    for mname in ['Metadata Bias (LR)', 'Airline-Segment LF', 'TF-IDF + LR', 'Hybrid (Meta+TFIDF+Lex)']:
        platt = fit_platt_calibrator(vp_map[mname], y_va)
        iso = fit_isotonic_calibrator(vp_map[mname], y_va)
        for cname, pe in [('Uncalibrated', tp_map[mname]), ('Validation Platt', platt(tp_map[mname])), ('Validation Isotonic', iso(tp_map[mname]))]:
            met = compute_classification_metrics(y_te, pe)
            cal_rows.append({'Split': sname, 'Model': mname, 'Calibration': cname, **{k: met[k] for k in ['roc_auc', 'accuracy', 'f1_macro', 'log_loss', 'brier_score', 'ece']}})

cal_df = pd.DataFrame(cal_rows)
display(cal_df.round(4))

hyb_platt_s = fit_platt_calibrator(strat_val_probs['Hybrid (Meta+TFIDF+Lex)'], val_s['recommended'].to_numpy())(strat_test_probs['Hybrid (Meta+TFIDF+Lex)'])
hyb_iso_s = fit_isotonic_calibrator(strat_val_probs['Hybrid (Meta+TFIDF+Lex)'], val_s['recommended'].to_numpy())(strat_test_probs['Hybrid (Meta+TFIDF+Lex)'])
plot_confusion_and_calibration(
    y_te_s, strat_test_probs['Hybrid (Meta+TFIDF+Lex)'], hyb_platt_s,
    model_name='Hybrid Model', cal_label='Validation Platt',
    probs_cal2=hyb_iso_s, cal_label2='Validation Isotonic',
    save_path=FIG_DIR / 'confusion_and_calibration.png',
)
plt.show()
"""))

cells.append(code_cell("""
# Error analysis: themes, confidence, and representative FP/FN examples
probs_hyb = strat_test_probs['Hybrid (Meta+TFIDF+Lex)']
err_df = test_s.copy()
err_df['y_true'] = y_te_s
err_df['y_prob'] = probs_hyb
err_df['y_pred'] = (probs_hyb >= 0.5).astype(int)
err_df['confidence'] = np.maximum(probs_hyb, 1.0 - probs_hyb)
err_df['bucket'] = np.where((err_df['y_true']==0)&(err_df['y_pred']==1), 'FP',
                   np.where((err_df['y_true']==1)&(err_df['y_pred']==0), 'FN',
                   np.where(err_df['y_true']==1, 'TP', 'TN')))

dom = extract_domain_features(err_df, 'full_text')
for idx, name in enumerate(get_domain_feature_names('all')):
    err_df[name] = dom[:, idx]
err_df['mixed_cue'] = err_df['full_text'].str.contains(r'\\b(?:however|although|despite|though|except|overall|bit|slightly|but)\\b', case=False, regex=True)

theme_tbl = err_df.groupby('bucket').agg(
    count=('y_true', 'size'),
    mean_prob=('y_prob', 'mean'),
    mean_conf=('confidence', 'mean'),
    mixed_cue_pct=('mixed_cue', lambda s: s.mean()*100),
    delay_cancel_pct=('lex_delay_cancel', lambda s: (s>0).mean()*100),
    baggage_pct=('lex_baggage', lambda s: (s>0).mean()*100),
    crew_pct=('lex_crew_service', lambda s: (s>0).mean()*100),
    fees_refund_pct=('lex_fees_refund', lambda s: (s>0).mean()*100),
).loc[['TN', 'FP', 'FN', 'TP']]
display(theme_tbl.round(2))

fps = err_df[err_df['bucket'] == 'FP'].sort_values('y_prob', ascending=False)
fns = err_df[err_df['bucket'] == 'FN'].sort_values('y_prob', ascending=True)
examples = pd.concat([fps.head(3), fps.tail(2), fns.head(3), fns.tail(2)])
ex_tbl = pd.DataFrame({
    'Type': examples['bucket'],
    'y_true': examples['y_true'],
    'p_hat': examples['y_prob'].round(4),
    'overall_rating': examples['overall_rating'],
    'airline': examples['airline'],
    'cabin': examples['cabin_type'],
    'excerpt': examples['full_text'].str.slice(0, 220).str.replace('\\n', ' ', regex=False),
})
pd.set_option('display.max_colwidth', 140)
display(ex_tbl)
pd.reset_option('display.max_colwidth')
"""))

cells.append(md_cell(r"""
**Error & Calibration Insights:**
- **Lower Confidence on Genuine Mistakes, Plus Possible Label Inconsistency:** Correct predictions have mean confidence `0.94` (`TN`) and `0.91` (`TP`), whereas `FP` (`0.73`) and `FN` (`0.75`) are substantially less confident on average. Inspecting the highest-confidence errors reveals **possible label inconsistency or noise** in the underlying dataset: e.g., a *La Compagnie* review titled *"exceeded our expectations"* with `overall_rating = 9.0/9` is labeled `recommended = 0`, and a *Royal Jordanian* complaint (*"refused to reimburse me"*, `overall_rating = 1.0/9`) is labeled `recommended = 1`.
- **Mixed Sentiment, Negation & Stop-Word Removal:** `75.4%` of False Positives contain hedging/contrast cues (`but`, `however`, `although`), and `45.3%` of False Negatives mention delays/cancellations—sometimes negated (e.g., *"no problems or delays"*) or blamed on another carrier. Because `TfidfVectorizer` uses `stop_words="english"` (which drops `"not"`, `"no"`, and `"never"`), negated complaints and positive statements without negation tokens are harder for linear n-grams to separate.
- **Calibration (Dataset-Specific Evaluation):** On the stratified test set, Hybrid has `ECE = 0.0151` and `Brier = 0.0534`, and **validation-fitted Platt scaling** cuts ECE to **`0.0065`** (`0.0394 → 0.0090` for TF-IDF + LR). On the temporal shift split, Platt scaling reduces TF-IDF + LR ECE from **`0.0452 → 0.0064`** (and Hybrid `0.0233 → 0.0092`) without changing ROC-AUC (`0.9712`). Because calibration shifts depend on validation-vs-test prior alignment, these improvements are specific to this dataset and split design.
"""))

# ==============================================================================
# SECTION 4D: SUBGROUP RELIABILITY
# ==============================================================================
cells.append(md_cell(r"""
### 4D. Passenger & Review Subgroup Reliability
We evaluate `Hybrid` against the `Airline Rate` baseline across `cabin_type`, `traveller_type`, `verified`, review era, airline volume tier, and sub-rating completeness to check for hidden failure modes or accuracy paradoxes.
"""))

cells.append(code_cell("""
te_sub = test_s_t1.copy()
te_sub['period'] = pd.cut(te_sub['year'], bins=[2000, 2015, 2019, 2025], labels=['2002–2015', '2016–2019', '2020–2023']).astype(str)
tr_counts = train_s_t1['airline'].value_counts()
te_sub['airline_tier'] = te_sub['airline'].map(
    lambda a: 'High-Vol (>=50 train)' if tr_counts.get(a, 0) >= 50 else ('Mid-Vol (10–49 train)' if tr_counts.get(a, 0) >= 10 else 'Long-Tail (<10 train)')
)

hyb_p = strat_test_probs['Hybrid (Meta+TFIDF+Lex)']
base_p = strat_test_probs['Airline Rate']

for col in ['cabin_type', 'traveller_type', 'verified', 'period', 'airline_tier']:
    df_h = evaluate_by_segment(te_sub, hyb_p, segment_col=col, min_count=20)
    df_b = evaluate_by_segment(te_sub, base_p, segment_col=col, min_count=20)[['n_samples', col, 'roc_auc', 'f1_macro']].rename(
        columns={'roc_auc': 'base_roc_auc', 'f1_macro': 'base_f1_macro'}
    )
    merged = df_h.merge(df_b, on=[col, 'n_samples'])
    print(f'=== Subgroup: {col} ===')
    display(merged[['n_samples', col, 'pos_rate', 'roc_auc', 'base_roc_auc', 'accuracy', 'balanced_accuracy', 'recall', 'f1_macro', 'base_f1_macro']].round(4))

plot_subgroup_reliability(evaluate_by_segment(te_sub, hyb_p, segment_col='cabin_type'), 'cabin_type', title='Hybrid Subgroup Reliability by Cabin Type', save_path=FIG_DIR / 'subgroup_cabin_reliability.png')
plt.show()
plot_subgroup_reliability(evaluate_by_segment(te_sub, hyb_p, segment_col='traveller_type'), 'traveller_type', title='Hybrid Subgroup Reliability by Traveller Type', save_path=FIG_DIR / 'subgroup_traveller_reliability.png')
plt.show()
"""))

cells.append(md_cell(r"""
**Subgroup Findings (Specific to This Dataset and Stratified Evaluation Split):**
- **The `Unknown` Cabin Accuracy Paradox:** In `Unknown` cabin (`n=193`, positive rate `4.1%`—only 8 positive examples), Hybrid achieves **`96.4%` accuracy** yet only **`0.602` Macro-F1**, **`0.563` Balanced Accuracy**, and **`0.125` minority-class Recall** (1 of 8 positive reviews). High accuracy on heavily imbalanced subgroups reflects majority-class prevalence rather than balanced minority detection.
- **Consistent Uplift Over Airline Priors:** Across `traveller_type`, `verified`, era, and airline volume slices—especially **Long-Tail airlines** (`<10` train reviews, `n=220`), where `Airline Rate` falls to `0.656` ROC-AUC (`0.549` Macro-F1)—Hybrid holds **`0.984` ROC-AUC** (`0.913` Macro-F1), showing that text features retain strong discrimination on carriers with sparse historical review counts in this split. (*Note:* `First Class` test slice has only `n=39`, so small-sample variance applies.)
"""))

# ==============================================================================
# SECTION 4E: CREATIVE RESEARCH CONTRIBUTION
# ==============================================================================
cells.append(md_cell(r"""
### 4E. Creative Research Contribution: Recommendation-Language Masking Robustness
**Research Question:** *How sensitive are our linear text models when explicit recommendation/boycott template phrases are removed from the text?*

**Experimental Design (Rules Defined A Priori, Without Using Test Outcomes):**
- Using `mask_recommendation_language()` in `src/data_loader.py`, we strip narrow, explicit target-restatement phrases (`"would not recommend"`, `"highly recommend"`, `"never fly again"`, `"stay away"`, `"avoid this airline"`) and replace them with whitespace (**never** inserting a `[MASK]` token, which could itself leak class frequency).
- We compare three conditions on both **Hybrid** and **TF-IDF + LR (Text Only)**:
  1. `Orig Train -> Orig Test`
  2. `Orig Train -> Masked Test` (tests inference sensitivity when explicit cues disappear)
  3. `Masked Train -> Masked Test` (tests whether training on text without those explicit templates retains accuracy)
- Crucially, we report performance both on the **full test set (`n=4,610`)** and specifically on the **affected subset (`changed == True`, `n=574`)** so results are not diluted by unaffected reviews. We also check how many test reviews still retain non-template `\brecommend` mentions after masking.
"""))

cells.append(code_cell("""
tr_mask_txt, tr_changed = mask_recommendation_language(train_s_t1['full_text'])
te_mask_txt, te_changed = mask_recommendation_language(test_s_t1['full_text'])

train_m = train_s_t1.copy(); train_m['full_text'] = tr_mask_txt
test_m = test_s_t1.copy(); test_m['full_text'] = te_mask_txt
changed_idx = te_changed.to_numpy()

print(f'Train reviews modified: {tr_changed.sum():,} / {len(train_s_t1):,} ({tr_changed.mean():.2%})')
print(f'Test reviews modified : {te_changed.sum():,} / {len(test_s_t1):,} ({te_changed.mean():.2%}) | Subset pos rate: {y_te_s[changed_idx].mean():.2%}')
print(f"Test reviews still containing '\\\\brecommend' after narrow regex mask: {int(test_m['full_text'].str.contains(r'\\brecommend', case=False, regex=True).sum()):,}")

# Representative before/after masking examples
sample_ex = []
for idx in test_s_t1[te_changed].sample(4, random_state=42).index:
    sample_ex.append({
        'recommended': int(test_s_t1.loc[idx, 'recommended']),
        'original_excerpt': test_s_t1.loc[idx, 'full_text'][:180],
        'masked_excerpt': test_m.loc[idx, 'full_text'][:180],
    })
pd.set_option('display.max_colwidth', 150)
display(pd.DataFrame(sample_ex))
pd.reset_option('display.max_colwidth')

rob_rows = []
for mlabel, factory in [
    ('Hybrid (Meta+TFIDF+Lex)', lambda: HybridRecommendationClassifier(max_features=20000, min_df=3, C=tune_s['Hybrid (Meta+TFIDF+Lex)']['C'])),
    ('TF-IDF + LR (Text Only)', lambda: TfidfTextClassifier(max_features=20000, min_df=3, C=tune_s['TF-IDF + LR']['C'])),
]:
    m_orig = factory().fit(train_s_t1)
    m_mask = factory().fit(train_m)
    for cname, mod, eval_df in [
        ('1. Orig Train -> Orig Test', m_orig, test_s_t1),
        ('2. Orig Train -> Masked Test', m_orig, test_m),
        ('3. Masked Train -> Masked Test', m_mask, test_m),
    ]:
        p = mod.predict_proba(eval_df)
        ma = compute_classification_metrics(y_te_s, p)
        ms = compute_classification_metrics(y_te_s[changed_idx], p[changed_idx])
        rob_rows.append({
            'model': mlabel, 'condition': cname, 'n_test': len(eval_df), 'n_masked_subset': int(changed_idx.sum()),
            'roc_auc': ma['roc_auc'], 'pr_auc': ma['pr_auc'], 'accuracy': ma['accuracy'], 'f1_macro': ma['f1_macro'],
            'subset_roc_auc': ms['roc_auc'], 'subset_pr_auc': ms['pr_auc'], 'subset_accuracy': ms['accuracy'], 'subset_f1_macro': ms['f1_macro'],
        })

rob_df = pd.DataFrame(rob_rows)
display(rob_df.round(4))
plot_robustness_masking(rob_df[rob_df['model'] == 'TF-IDF + LR (Text Only)'].copy(), save_path=FIG_DIR / 'robustness_masking.png')
plt.show()

# Inspect top positive and negative n-grams on Original vs. Masked TF-IDF models
txt_o = TfidfTextClassifier(max_features=20000, min_df=3, C=tune_s['TF-IDF + LR']['C']).fit(train_s_t1)
txt_m = TfidfTextClassifier(max_features=20000, min_df=3, C=tune_s['TF-IDF + LR']['C']).fit(train_m)
pos_o, neg_o = extract_top_text_features(txt_o.vectorizer, txt_o.clf.coef_[0], top_k=10)
pos_m, neg_m = extract_top_text_features(txt_m.vectorizer, txt_m.clf.coef_[0], top_k=10)
display(pd.concat([
    pos_o.rename(columns={'term': 'pos_orig', 'weight': 'w_pos_o'}),
    pos_m.rename(columns={'term': 'pos_masked', 'weight': 'w_pos_m'}),
    neg_o.rename(columns={'term': 'neg_orig', 'weight': 'w_neg_o'}),
    neg_m.rename(columns={'term': 'neg_masked', 'weight': 'w_neg_m'}),
], axis=1).round(3))
"""))

cells.append(md_cell(r"""
**Interpretation (Careful & Non-Causal):**
- Masking explicit recommendation and boycott templates modifies **`13.8%` (`2,063`) of training reviews** and **`12.5%` (`n=574`) of test reviews** (which skew negative: `18.5%` positive).
- Even inside that **`n=574` affected subset**, removing these explicit phrases reduces `TF-IDF + LR` by only **`0.0013` ROC-AUC** (`0.9872 → 0.9859`) and **`0.0030` Macro-F1** (`0.9214 → 0.9184`); retraining on masked text preserves `0.9860` subset ROC-AUC.
- Top negative weights remain grounded in service-complaint terms (`worst`, `hours`, `rude`, `terrible`, `poor`, `delayed`, `cancelled`) and positive weights in positive terms (`good`, `excellent`, `great`, `professional`, `comfortable`, `friendly`).
- **Caveat:** `90` test reviews still contain non-template `\brecommend` phrasing (e.g., *"still recommend the airline"*, *"recommend the Business class"*), English stop-word removal (`"not"`, `"no"`, `"never"`) affects how negation-based recommendation templates are represented even before masking, and TF-IDF remains a bag-of-words linear classifier. Thus, this result shows low sensitivity to the targeted explicit phrases under this evaluation design—not semantic understanding or causal reasoning.
"""))

# ==============================================================================
# SECTION 4F: TASK 2 SERVICE DRIVERS
# ==============================================================================
cells.append(md_cell(r"""
### 4F. Task 2: What Factors Are Most Strongly Associated with Recommendations?
To answer our title question directly, we examine the 7 numeric service sub-ratings across `cabin_type` and `traveller_type` using **both** standardized multivariate L2 Logistic Regression (equipped with **missingness indicators** for era-structured missingness) and **pairwise bivariate Pearson correlations** (to diagnose collinearity among the 7 ratings, which correlate at $r = 0.59\text{–}0.81$ overall). Because Task 2 is a descriptive segment attribution analysis (not held-out prediction), we fit on `df` for subgroup statistical power and verify consistency against `train_s`-only fits (`models/subrating_drivers_cabin_train.csv`). **All coefficients represent observational predictive associations, not causal effects.**
"""))

cells.append(code_cell("""
drv_cabin = analyze_subrating_drivers(df, group_col='cabin_type', min_group_size=30, include_missing_indicators=True)
drv_cabin_tr = analyze_subrating_drivers(train_s, group_col='cabin_type', min_group_size=30, include_missing_indicators=True)
biv_cabin = analyze_subrating_bivariate(df, group_col='cabin_type', min_group_size=30)
drv_trav = analyze_subrating_drivers(df, group_col='traveller_type', min_group_size=30, include_missing_indicators=True)
biv_trav = analyze_subrating_bivariate(df, group_col='traveller_type', min_group_size=30)

print('=== Standardized Multivariate Log-Odds Coefficients by Cabin Type (Full Data, with Missingness Indicators) ===')
display(drv_cabin.round(3))
print('=== Train-Only Sensitivity Check (Stratified Train, Cabin Type) ===')
display(drv_cabin_tr.round(3))
print('=== Bivariate Pearson Correlations with Recommended by Cabin Type ===')
display(biv_cabin.round(3))

plot_subrating_drivers(drv_cabin, save_path=FIG_DIR / 'subrating_drivers_by_cabin.png', title='Sub-Rating Drivers of Airline Recommendation by Cabin Type')
plt.show()

print('=== Standardized Multivariate Log-Odds Coefficients by Traveller Type ===')
display(drv_trav.round(3))
plot_subrating_drivers(drv_trav, save_path=FIG_DIR / 'subrating_drivers_by_traveller.png', title='Sub-Rating Drivers of Airline Recommendation by Traveller Type')
plt.show()

# Disagreement check: High average sub-ratings (>= 4.0) yet not recommended
sub_mean = df[SUBRATING_COLS].mean(axis=1)
n_rated = df[SUBRATING_COLS].notna().sum(axis=1)
high_no = df[(n_rated >= 3) & (sub_mean >= 4.0) & (df['recommended'] == 0)]
low_yes = df[(n_rated >= 3) & (sub_mean <= 2.0) & (df['recommended'] == 1)]
print(f'Disagreement cases (>=3 sub-ratings): High mean >=4.0 yet Not Recommended = {len(high_no)} | Low mean <=2.0 yet Recommended = {len(low_yes)}')
"""))

cells.append(md_cell(r"""
**Evidence-Based Answer — Associations with Airline Recommendations (Non-Causal):**
1. **`Value for Money` Shows the Strongest Association Across Segments:** Across both multivariate log-odds (`+2.05` to `+2.73`) and bivariate correlation ($r = 0.82\text{–}0.88$), `value_for_money` exhibits the largest predictive weight for `recommended` (consistent in both full-data and train-only fits).
2. **Human Service (`Cabin Staff` & `Ground Service`) Ranks Next:** In `Economy Class` (`n=19,129`), `ground_service` (`+1.19`, $r=0.81$) and `cabin_service` (`+0.57`, $r=0.71$) carry strong positive weights, whereas in `Business Class` (`n=2,097`) and `First Class` (`n=186`), `cabin_service` (`+0.89` / `+1.41`) has a larger coefficient than `ground_service` (`+0.70` / `+0.82`).
3. **Why Missingness Indicators & Collinearity Diagnostics Matter:** Adding missingness indicators corrected the earlier `Economy Class` underestimation of `ground_service` (`0.43 → 1.19`). Meanwhile, the negative multivariate coefficient for `seat_comfort` in `First Class` (`-0.59`, `n=186`) despite a strong positive bivariate correlation ($r = +0.725$) illustrates **collinearity suppression** among correlated ratings ($r = 0.54\text{–}0.84$ in First Class; `0.59–0.81` overall) in small subgroups; likewise `Unknown` cabin (`95.7%–99.7%` missing sub-ratings, `wifi_connectivity` constant after imputation) should not be interpreted substantively.
4. **Operational Takeaways & Limitations:** Text mentions of operational disruptions (delays, cancellations, baggage, refund disputes) appear in `45.5%` of the `66` high-subrating disagreement reviews (`>=4.0` mean yet `recommended=0`), alongside `138` low-subrating (`<=2.0`) yet `recommended=1` rows. Because Skytrax reviews are self-selected and observational, these weights summarize predictive associations rather than causal treatment effects.
"""))

# ==============================================================================
# SECTION 5: RELATED WORK
# ==============================================================================
cells.append(md_cell(r"""
---
## Section 5: Discussion of Related Work

Our project sits at the intersection of **multi-aspect review modeling** (CSE 158/258 core literature) and **aviation service-quality text mining**. Below we review seven verifiable peer-reviewed studies and synthesize how our methodology and findings align with or extend them.

### 5.1 Literature Comparison Table

| Study | Venue & Year | Dataset / Domain | Methodology | Key Findings | Relation & Comparison to Our Work |
|---|---|---|---|---|---|
| **Wang, Lu, & Zhai** ([DOI: 10.1145/1835804.1835903](https://doi.org/10.1145/1835804.1835903)) | ACM KDD 2010 | Hotel reviews (TripAdvisor) with overall ratings + text | **Latent Aspect Rating Analysis (LARA)** / probabilistic latent rating regression | Infers each reviewer's latent aspect ratings and relative aspect weights from review text and overall ratings without explicit aspect scores. | Motivates separating text-only prediction (Task 1) from explicit sub-rating weights (Task 2), and explains why aspect weights differ across segments. |
| **McAuley, Leskovec, & Jurafsky** ([DOI: 10.1109/ICDM.2012.110](https://doi.org/10.1109/ICDM.2012.110)) | IEEE ICDM 2012 | ~5M multi-aspect reviews (BeerAdvocate, RateBeer, Pubs, Amazon, Audible; plus CitySearch) | **PALE LAGER**: disentangles aspect content vs. sentiment words + pairwise aspect-rating model | Explicitly modeling inter-aspect correlations (`CC = 0.29–0.74`) alongside segmented text is critical for recovering missing aspect ratings. | Parallels our collinearity finding ($r=0.59\text{–}0.81$ across the 7 airline sub-ratings) and motivates explicit missingness handling in Task 2. |
| **Koren, Bell, & Volinsky** ([DOI: 10.1109/MC.2009.263](https://doi.org/10.1109/MC.2009.263)) | IEEE *Computer* 2009 | Netflix Prize user-item ratings | Regularized bias + **Matrix Factorization (SVD)** | Combining global mean, user/item biases, and low-rank latent factors captures interaction structure beyond global popularity. | Directly underpins our `MetadataBiasClassifier` and `AirlineSegmentLatentFactor` ($\sigma(\alpha + b_a + b_s + \gamma_a^\top\gamma_s)$) baselines. |
| **McAuley & Leskovec** ([DOI: 10.1145/2507157.2507163](https://doi.org/10.1145/2507157.2507163)) | ACM RecSys 2013 | ~42M reviews (Amazon, BeerAdvocate, RateBeer, Cellartracker, Citysearch, Yelp Phoenix) | **HFT (Hidden Factors and Hidden Topics)** linking MF + LDA | Coupling latent rating factors with review text topics improves MSE (~6.7% over MF at $K=5$) and substantially helps **cold-start** items. | Directly mirrors our **Long-Tail airline** and **temporal unseen-carrier** results: `Airline Rate` falls to `0.656` ROC-AUC on `<10`-review airlines, while Hybrid text holds `0.984`. |
| **Sezgen, Mason, & Mayer** ([DOI: 10.1016/j.jairtraman.2019.04.001](https://doi.org/10.1016/j.jairtraman.2019.04.001)) | *J. Air Transport Management* 2019 | >5,000 TripAdvisor airline reviews across 50 airlines | **Latent Semantic Analysis (LSA)** across FSC/LCC & cabins | Economy satisfaction centers on friendly/helpful staff; premium cabins emphasize product value; dissatisfaction stems from seats, luggage/flight disruptions, and staff behavior. | Aligns with our TF-IDF n-grams (`rude`, `worst`, `hours`, `friendly`), domain lexicons, and higher `cabin_service` weights in Business/First vs. Economy. |
| **Brochado, Rita, Oliveira, & Oliveira** ([DOI: 10.1108/IJCHM-09-2017-0572](https://doi.org/10.1108/IJCHM-09-2017-0572)) | *Int. J. Contemp. Hospitality Mgmt* 2019 | 1,200 social-media reviews across 6 airlines | Mixed quantitative–qualitative content analysis | Identifies 9 themes (`flights`, `airport`, `staff`, `classes`, `seats`, `services`, `entertainment`, `airlines`, `fly`); low value-for-money links with `airport` and `flights` themes. | Parallels our Task 2 finding that `value_for_money` ($r=0.82\text{–}0.88$) and `ground_service` (`+1.19` in Economy) strongly associate with recommendations. |
| **Lucini, Tonetto, Fogliatto, & Anzanello** ([DOI: 10.1016/j.jairtraman.2019.101760](https://doi.org/10.1016/j.jairtraman.2019.101760)) | *J. Air Transport Management* 2020 (Vol. 83) | >55,000 online customer reviews (>400 airlines, 170 countries) | **LDA** (27 dimensions, 882 adjectives) + recommendation prediction & regression | Predicts airline recommendation at **79.95% accuracy**; regression ranks **cabin staff, onboard service, and value for money** as top 3 drivers, varying by cabin class. | Extends prior airline recommendation mining with **rating-excluded text+metadata modeling**, **chronological unseen-carrier evaluation**, **paired-bootstrap ablations**, and **phrase masking**. |

### 5.2 Synthesis: How Our Results Connect to and Extend Prior Literature
1. **Combining Text and Context Under Cold-Start and Distribution Shift:** Consistent with *McAuley & Leskovec (2013)*, review text substantially mitigates the cold-start limitation of pure metadata/latent-factor models (*Koren et al. 2009*): on long-tail airlines (`<10` training reviews), `Hybrid` (`0.984` ROC-AUC) strongly outperforms `Airline Rate` (`0.656`). Our chronological split further shows that when `60.6%` of recent test reviews (`47` carriers) are absent from older training data and positive rates shift (`38.8% → 23.8%`), static metadata baselines degrade sharply (`Metadata Bias` `0.780 → 0.616`), leaving text-only `TF-IDF + LR` (`0.9712`) and `Hybrid` (`0.9709`) with no statistically detectable ROC-AUC difference under review-level bootstrap (`95% CI [-0.0013, +0.0018]`).
2. **Structured vs. Unstructured Signals:** *Wang et al. (2010)* and *McAuley et al. (2012)* emphasize that aspects are correlated and differently weighted across reviewers. Consistent with those observations, our 7 airline sub-ratings correlate at $r=0.59\text{–}0.81$, adding missingness indicators avoids underestimating `ground_service` (`0.43 → 1.19`), and—aligning with *Sezgen et al. (2019)*, *Brochado et al. (2019)*, and *Lucini et al. (2020)*—**value for money**, **cabin/ground staff service**, and **delay/disruption cues** exhibit the strongest observational associations with recommendation.
3. **Methodological Caution on Cross-Study Comparisons:** Although *Lucini et al. (2020)* also predicted binary airline recommendations (`79.95%` accuracy using 27 LDA dimensions and 882 adjectives), a direct head-to-head accuracy comparison with our stratified (`93.0%`) or temporal (`94.4%`) models is non-equivalent because the corpora, sampling periods, carrier caps (`>55,000` OCRs vs. `23,046` deduplicated reviews with `100`-review caps), feature sets (LDA topics vs. 20k TF-IDF + metadata), and evaluation splits differ. Similarly, *Sezgen et al. (2019)* and *Brochado et al. (2019)* are descriptive semantic/content analyses without supervised classification metrics.
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (.venv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.16",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {len(cells)} cells to {NB_PATH}")

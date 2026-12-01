# Research Enhancements — CSE 158 Assignment 2

**Project:** *What Actually Drives Airline Recommendations?*  
**Baseline Preserved:** `notebooks/workbook.original_backup.ipynb` + existing `src/` classes and EDA figures.

---

## 1. Methodological Fixes & Audit Improvements

1. **Eliminated Cross-Split Duplicate-Body Leakage (`src/data_loader.py`):**
   - *Finding:* The original `load_airline_reviews_dataset()` deduplicated on `["airline", "full_text"]` (`23,171 → 23,049`), leaving `3` pairs with identical `review_text` bodies and different `review_title` headers (`2` crossed stratified train/test and `1` crossed temporal train/val).
   - *Fix:* Extended deduplication (`deduplicate_review_text=True`) to `["airline", "review_text"]`, producing **`23,046` unique `(airline, review_text)` rows** with **0** exact or punctuation-normalized `review_text` overlap across stratified train/test (and `0` exact `review_text` overlap across temporal train/val/test).
2. **Dataset Auto-Discovery Fallback (`src/data_loader.py`):**
   - `find_dataset_csv()` checks `dataset/` first and falls back to `Airline_review.csv` at the repository root so `scripts/` and `notebooks/workbook.ipynb` run cleanly on the real dataset without moving files.
3. **Validation-Only Hyperparameter Tuning & Matched Feature Budget (`scripts/`, `workbook.ipynb`):**
   - The original notebook generated `val_df` (`3,458` rows) without using it and gave `Hybrid` `25,000` TF-IDF features vs. `20,000` for `TF-IDF + LR`.
   - All hyperparameters (`C`, `smoothing`, `n_factors`, `reg`, `alpha`) are now selected strictly on `val_df` separately for Stratified and Temporal splits, with a matched `max_features=20,000, min_df=3` vocabulary across all text models and ablations.
4. **Explicit Task 2 Missingness Indicators & Collinearity Diagnostics (`src/models.py`):**
   - Added `MissingIndicator` (`isna()`) features and `keep_empty_features=True` in `analyze_subrating_drivers()`, resolving the mismatch between the original notebook's claim and implementation (correcting `Economy Class` `ground_service` from `0.428` to `1.185`).
   - Added `analyze_subrating_bivariate()` to pair multivariate coefficients against pairwise Pearson correlations, diagnosing collinearity sign flips in small subgroups (`First Class`, `n=186`).
5. **Clear Retrospective Task Definition & Enforced DataFrame Guard:**
   - Explicitly framed Task 1 as *retrospective* text-and-context recommendation classification (not pre-flight satisfaction forecasting), stripped `overall_rating` and all 7 `SUBRATING_COLS` via `select_task1_dataframe(..., include_target=True)` before passing splits into Task 1 classifiers, and enforced `assert_no_task1_leakage(..., allow_target=True)` inside Task 1 `.fit()` methods.
   - Clipped `TfidfRatingRegressor` predictions to the observed `[1, 9]` target scale (`min_rating=1.0, max_rating=9.0`, updated from `[1, 10]`).

---

## 2. New Evaluation & Research Contributions

1. **Expanded Metric Suite (`src/evaluate.py`):** Added `balanced_accuracy`, `precision`, `recall`, `f1`, `brier_score`, and 10-bin `ece` alongside `roc_auc`, `pr_auc` (Average Precision), `accuracy`, `f1_macro`, and `log_loss`, plus `TfidfRatingRegressor` evaluation vs. a training-mean baseline.
2. **Chronological Temporal Generalization (`scripts/run_full_experiments.py`, `workbook.ipynb` Section 4A):**
   - Evaluated all 6 Task 1 models and regression on `2002-01-06..2022-06-29` (train, `38.8%` pos) → `2022-06-29..2023-02-15` (val, `25.8%` pos) → `2023-02-15..2023-07-27` (test, `23.8%` pos).
   - Observed a sharp divergence: metadata baselines degrade sharply (`Metadata Bias` AUC `0.7802 → 0.6160`, ECE `0.0206 → 0.1310`). Plausible contributing factors include **`47` unseen airlines (`2,793 / 4,609 = 60.6%` of temporal test rows absent from `train_t` under the 100-review cap)**, **class-prevalence shift (`38.8% → 23.8%`)**, and post-2020 changes. Meanwhile, `TF-IDF + LR` (`0.9712` ROC-AUC, `0.9416` PR-AUC) and `Hybrid` (`0.9709`, `0.9388`) show no statistically detectable ROC-AUC difference under review-level bootstrap (`95% CI [-0.0013, +0.0018]`).
3. **Controlled 8-Variant Feature Ablation + 1,000-Sample Review-Level Paired Bootstrap CIs (`Section 4B`):**
   - Found that removing the 8 handcrafted domain features (`Without Domain`) yields a tiny difference (`0.9740` vs. `Full Hybrid` `0.9736`, `Δ = +0.0004`, 95% CI `[-0.0003, +0.0010]` including zero), showing no statistically detectable ROC-AUC gain above 20k TF-IDF + Metadata in this setup. Metadata adds `+0.0102` ROC-AUC on random splits (`[-0.0134, -0.0071]`), whereas on temporal splits `TF-IDF Only` (`0.9709`) and `Full Hybrid` (`0.9709`) have overlapping bootstrap CIs. *(Note: the review-level bootstrap assumes independent review observations and does not capture potential within-airline clustering.)*
4. **Error Analysis & Validation-Only Probability Calibration (`Section 4C`):**
   - Quantified error themes (`75.4%` of FPs contain mixed-sentiment hedging cues; `45.3%` of FNs mention delays/cancellations), documented possible label inconsistency or noise (`overall_rating=9.0` paired with `recommended=0`), and applied validation-fitted Platt & Isotonic calibration (cutting Hybrid stratified ECE `0.0151 → 0.0065` and temporal TF-IDF ECE `0.0452 → 0.0064`).
5. **Subgroup Reliability Across 6 Dimensions (`Section 4D`):**
   - Evaluated `cabin_type`, `traveller_type`, `verified`, era, airline volume tier, and sub-rating completeness against `Airline Rate`, diagnosing the `Unknown` cabin accuracy paradox (`96.4%` accuracy vs. `0.602` Macro-F1 and `0.125` recall on `8` positive cases) and Long-Tail airline uplift (`0.984` vs. `0.656` ROC-AUC).
6. **Creative Contribution — Recommendation-Language Masking Robustness (`Section 4E`):**
   - Designed an a priori whitespace-deletion masking rule (`mask_recommendation_language()`) affecting `13.77%` of train and `12.45%` (`n=574`) of test reviews.
   - Even inside the `574`-review affected subset, `TF-IDF + LR` retains `0.9859` ROC-AUC (`-0.0013`) at inference and `0.9860` when retrained on masked text, showing low sensitivity to those explicit templates (while `90` test reviews still retain non-template `\brecommend` phrases).
7. **Verified Related Work Synthesis (`Section 5`):**
   - Integrated 7 peer-reviewed papers verified against Crossref/OpenAlex/Semantic Scholar DOIs (*Wang, Lu & Zhai 2010*; *McAuley, Leskovec & Jurafsky 2012*; *Koren, Bell & Volinsky 2009*; *McAuley & Leskovec 2013*; *Sezgen, Mason & Mayer 2019*; *Brochado et al. 2019*; *Lucini et al. 2020*).

---

## 3. Limitations
- **Exploratory Evaluation Scope:** While model parameters, hyperparameters, and calibrators are fit strictly on `train_df` / `val_df`, successive diagnostic follow-ups (error analysis, `Unknown` cabin slicing, shared-`C` ablation) were informed by observed test results rather than a single-shot untouched confirmatory holdout.
- **Observational Selection & Scraping Caps:** Self-selected `airlinequality.com` reviews skew strongly negative (`66.2%` non-recommended), and `152` deduplicated (`155` raw) airlines are capped at `100` reviews. Associations do not establish causal effects.
- **Stop-Word Negation Loss & Bag-of-Words Limits:** Scikit-learn's `TfidfVectorizer(..., stop_words="english")` removes key negation words (`"not"`, `"no"`, `"never"`), limiting sensitivity to negated phrases (e.g., *"no problems or delays"*); narrow masking rules leave `90` test reviews with non-template `\brecommend` mentions.
- **Review-Level Bootstrap Independence Assumption:** The 1,000-sample paired bootstrap treats reviews as independent and does not account for potential within-airline clustering.
- **Small Subgroup Variance & Extreme Missingness:** `First Class` test slice (`n=39`) and `First Class` sub-rating driver sample (`n=186`) have wider uncertainty and collinearity instability (`r = 0.54–0.84`), while `Unknown` cabin (`n=988`) has `95.7%–99.7%` missing sub-ratings.
- **Temporal Boundary Mixing & Unseen Carriers:** Row-count chronological splits divide reviews published on two boundary dates (`2022-06-29` and `2023-02-15`) and leave `47` airlines (`60.6%` of temporal test rows) absent from `train_t`.

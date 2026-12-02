# Presentation Guide (~20 Minutes) — CSE 158 Assignment 2

**Format:** Combined slide deck + live walkthrough of `submission/workbook.html` (peer graders watch the ~20-minute MP4 while following along in `workbook.html` without executing code).  
**Target Duration:** **19–21 minutes** (assignment limit: ~20 min ±10%, max ~22 min).  
**Important:** Ensure the final recorded video is exported as a standard `.mp4` (>1 MB) on Google Drive ("Anyone with the link") or YouTube and its single-line URL is placed in `submission/video_url.txt`, then verified with `python scripts/verify_submission.py`.

---

## Suggested Time Budget (20 Minutes Total)

| Segment | Topic | Slide + Code Split | Target Time |
|---|---|---|---|
| **1** | Title & **Section 1: Predictive Task & Anti-Leakage Framing** | 2 slides + `workbook.html` Sec 1 | **2.5 min** (`0:00–2:30`) |
| **2** | **Section 2: EDA, Data Collection & Audit Fixes** | 2 slides + 4 EDA charts | **3.5 min** (`2:30–6:00`) |
| **3** | **Section 3: Modeling Formulation, Complexity & Validation Tuning** | 2 slides + `src/` code walkthrough | **4.0 min** (`6:00–10:00`) |
| **4A–C** | **Section 4 (Part 1): Stratified vs. Temporal, Ablation, Calibration & Errors** | 3 slides + `workbook.html` Sec 4A–C | **5.0 min** (`10:00–15:00`) |
| **4D–F** | **Section 4 (Part 2): Subgroups, Masking Robustness & Service Drivers** | 2 slides + `workbook.html` Sec 4D–F | **3.0 min** (`15:00–18:00`) |
| **5** | **Section 5: Related Work Synthesis & Takeaways** | 1–2 slides + literature table | **2.0 min** (`18:00–20:00`) |

---

## Slide-by-Slide Outline & Speaking Points

### Slide 1–2: Section 1 — Predictive Task & Validity (`0:00–2:30`)
- **Hook:** Can we tell whether a passenger recommends an airline from what they *write* and their flight context—and more importantly, *what actually drives* their recommendation?
- **Core Task Separation:**
  - *Task 1 (Rating-Excluded Classification):* Predict `recommended` (0/1) from review text + flight metadata (`airline`, `cabin_type`, `traveller_type`, `verified`)—excluding `overall_rating` and the 7 sub-ratings. Clarify this is **retrospective** text classification (not pre-flight satisfaction forecasting).
  - *Task 2 (Diagnostic Attribution & Regression):* Regress `overall_rating` (1–9) from text (`TF-IDF + Ridge`) and model which sub-ratings are most strongly associated with recommendations across segments.
- **Baselines & Validity:** Course baselines (`Majority`, `Airline Rate`, `Metadata Bias LR`, `Airline-Segment LF`, `TF-IDF + LR`) vs. `Hybrid`, tested on **both** Stratified and Chronological Temporal splits plus a phrase-masking robustness test.

### Slide 3–4: Section 2 — EDA, Collection & Pre-processing (`2:30–6:00`)
- **Provenance & Skew:** Kaggle `juhibhojani/airline-reviews` (`airlinequality.com`), `23,171` raw rows, `497` airlines (`155` raw / `152` deduplicated capped at `100` reviews), `33.8%` positive rate, sharply bimodal `Overall_Rating` (`11,584` reviews score `1/9`).
- **Show `figures/eda_segments_verified.png` & `figures/eda_temporal_drift_and_length.png`:**
  - Premium cabins recommend at `54–58%` vs. `32.9%` Economy (`3.2%` `Unknown` cabin).
  - Positive rate drops from `53.3%` (2015) to `24.0–24.7%` (2022–2023).
- **Audit Fixes & Code Walkthrough (`src/data_loader.py`):**
  - Stripped `"Trip Verified |"` prefixes; parsed `Review Date` (`0` missing vs. `3,754` missing `Date Flown`).
  - **Catch:** Extended deduplication from `(airline, full_text)` (`23,049`) to `(airline, review_text)` (`23,046`) to eliminate `3` duplicate bodies (`2` previously crossed train/test).

### Slide 5–6: Section 3 — Modeling & Code Walkthrough (`6:00–10:00`)
- **Formulations (on slide):** L2 Logistic Regression loss, Ridge loss, and `AirlineSegmentLatentFactor` ($\sigma(\alpha + b_a + b_s + \gamma_a^\top \gamma_s)$).
- **Code Walkthrough (`src/baselines.py` & `src/models.py` in `workbook.html`):**
  - Show `HybridRecommendationClassifier._build_features` stacking sparse One-Hot metadata + 20k TF-IDF (1–2 grams) + 8 standardized domain/lexicon features.
  - **Rigor fix:** Matched `max_features=20,000` across text models and tuned all hyperparameters (`C`, `smoothing`, `k`, `reg`, `alpha`) strictly on `val_df` (`3,457` rows).
  - **Complexity tradeoffs:** Sparse LR trains in `1.4–3.1s`; metadata LR `<0.04s`; SGD LF `~2.3s`.

### Slide 7–9: Section 4 (Part 1) — Evaluation, Temporal Drift, Ablation & Calibration (`10:00–15:00`)
- **Stratified vs. Temporal (`figures/temporal_vs_stratified.png`):**
  - Stratified: `Hybrid` (`0.9736` AUC, `0.9536` PR-AUC) beats `TF-IDF + LR` (`0.9639`, `0.9328`) and all metadata baselines (`0.737–0.782`).
  - **Key Finding (Temporal `2023-02..2023-07`, `23.8%` pos):** Metadata baselines degrade sharply (`Metadata Bias` `0.780 → 0.616` AUC, ECE `0.021 → 0.131`), with plausible contributors including **`47` unseen airlines (`60.6%` of test rows absent from `train_t`)**, class-prevalence shift (`38.8% → 23.8%`), and post-2020 drift, while `TF-IDF + LR` (`0.9712` AUC) and `Hybrid` (`0.9709` AUC) show no statistically detectable ROC-AUC difference under review-level bootstrap (`95% CI [-0.0013, +0.0018]`). Text features remain more stable than static carrier priors across these shifts.
  - Secondary regression: `TF-IDF + Ridge` achieves `R² = 0.469` (`RMSE = 2.09`) stratified and `R² = 0.402` (`RMSE = 1.89`) temporally.
- **Controlled Ablation (`figures/ablation_study.png`):**
  - Removing the 8 handcrafted domain features (`Without Domain`) gives `0.9740` AUC (`+0.0004`, 95% CI `[-0.0003, +0.0010]` including zero): **no detectable AUC gain beyond 20k n-grams**.
  - Removing Metadata drops stratified AUC by `-0.0102` (`[-0.0134, -0.0071]`), whereas temporally `TF-IDF Only` (`0.9709`) and `Full Hybrid` (`0.9709`) overlap.
- **Calibration & Errors (`figures/confusion_and_calibration.png`):**
  - Validation-fitted Platt scaling reduces ECE (`0.0151 → 0.0065` stratified; `0.0452 → 0.0064` temporal for TF-IDF).
  - Errors cluster on mixed-sentiment reviews (`75.4%` of FPs have `but`/`however` cues), negated phrases, and occasional possible label inconsistency (`overall_rating=9.0` marked `no`).

### Slide 10–11: Section 4 (Part 2) — Subgroups, Masking Robustness & Drivers (`15:00–18:00`)
- **Subgroups (`figures/subgroup_cabin_reliability.png`):**
  - Highlight the `Unknown` cabin accuracy paradox (`96.4%` accuracy vs. `0.602` Macro-F1 / `0.125` recall at `4.1%` pos) and Long-Tail airline uplift (`0.984` vs. `0.656` ROC-AUC).
- **Creative Contribution (`figures/robustness_masking.png`):**
  - Stripping explicit templates (`"never fly again"`, `"don't recommend"`) affects `12.5%` (`n=574`) of test reviews.
  - Even inside that `574`-review subset, `TF-IDF + LR` drops only `0.0013` ROC-AUC (`0.9872 → 0.9859`), showing low sensitivity to those explicit phrases while retaining service-complaint weights (`rude`, `hours`, `delayed`, `friendly`, `comfortable`); note this is behavioral robustness, not proof of semantic understanding.
- **Task 2 Associations (`figures/subrating_drivers_by_cabin.png`):**
  - With missingness indicators added, `value_for_money` (`+2.05–2.73`, $r=0.82\text{–}0.88$) leads across all cabins, followed by `ground_service` (`+1.19` in Economy) and `cabin_service` (`+0.89–1.41` in Business/First). Explain collinearity caution in small subgroups (`First Class`, `n=186`) and non-causal interpretation.

### Slide 12: Section 5 — Related Work & Conclusion (`18:00–20:00`)
- Connect *Koren et al. (2009)* & *McAuley & Leskovec (2013)* (HFT) to our Long-Tail cold-start recovery (`0.656 → 0.984`).
- Connect *Wang et al. (2010)* (LARA) & *McAuley et al. (2012)* (PALE LAGER) to multi-aspect correlation ($r=0.59\text{–}0.81$) and missingness handling.
- Connect *Sezgen et al. (2019)*, *Brochado et al. (2019)*, and *Lucini et al. (2020)* (`79.95%` accuracy with LDA topics) to our airline service associations (`value_for_money`, `cabin_service`, `ground_service`, and disruption themes), noting why corpora and feature sets differ.
- Wrap up with 3 takeaways: **Text features remain far more stable across temporal/carrier shifts than static metadata; n-grams retain accuracy without explicit recommendation templates; Value & Staff Service show the strongest observational associations with recommendations.**

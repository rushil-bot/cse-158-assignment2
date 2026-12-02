# Project Technical Specification & Assignment 2 Reference

This document captures all assignment constraints, rubric details, modeling formulations, evaluation protocols, and related-work starting points so any teammate or AI coding assistant working inside `assignment2/` has complete context.

---

## 1. Official Assignment 2 Requirements & Rubric

Source: `../158 _ 258 2026 Assignment 2.pdf`

### Key Rules
* **Group Size:** Up to 4 members (grading does not depend on group size).
* **Timeline:** Tentatively due **Tuesday of Week 10**; peer grading due during **Week 11** (~1 week later). **Late submissions are not accepted** (aside from official OSD accommodations) because submissions must be compiled for peer distribution.
* **Grading (29 marks total):**
  * **25 marks:** 5 marks for each of the 5 sections below. Notebook and presentation are graded *together* (graders watch the ~20-min video while following along in `workbook.html`, without executing your code).
  * **4 marks:** Peer grading (`responses.txt`) in Week 11.
* **Length Guidance:** Target **~20 minutes** for the video; do not exceed by more than ~10% (22 min max).

### Required 5 Sections (5 Marks Each)
Sections can be reordered if the structure is unmistakable:
1. **Predictive Task Identification:** Define the task, evaluation protocol, relevant baselines (must include CSE 158/258 models even if external models are used), and validity checks.
2. **Exploratory Analysis, Data Collection & Pre-processing:** Context of where the dataset came from, how it was collected/processed, and supporting tables, plots, and statistics.
3. **Modeling:** ML problem formulation (inputs, outputs, loss/objective), pros/cons of approaches (complexity, efficiency, implementation challenges), and a code walkthrough.
4. **Evaluation:** Metric justification, trivial & course baselines, demonstration of improvement, and evaluation code walkthrough with tables/plots/statistics.
5. **Discussion of Related Work:** How historical `airlinequality.com` / Kaggle airline review datasets or similar multi-aspect review datasets were used before, how prior work approached similar tasks, and how our results compare.

### Rubric Scale (per section)
* **0:** Not covered.
* **1:** Covered, but contains errors, hard to understand, presentation doesn't match code, or *appears automatically generated*.
* **2:** Superficial; missing key elements or comparisons.
* **3:** Minimally acceptable; essential elements covered without much detail.
* **4:** Feature-complete; results "make sense" (or negative results are explained), explains metric tradeoffs, clear and easy to follow *(most common grade)*.
* **5:** Above-and-beyond; particularly thorough, interesting/novel approach, or clear excellence *(our target)*.

---

## 2. How to Hit 5/5 in Every Section (`juhibhojani/airline-reviews`)

1. **Rating-Exclusion Discipline + Temporal Split:**
   - Many public Kaggle notebooks accidentally leak `overall_rating` or sub-ratings when predicting `recommended` from text, inflating AUC artificially. Evaluating **both** a random stratified split (`14,979` / `3,457` / `4,610`, `33.83%–33.84%` pos) *and* a **chronological temporal split** (`14,980` [`38.77%` pos] / `3,457` [`25.77%` pos] / `4,609` [`23.84%` pos]) with stripped Task 1 DataFrames demonstrates clear methodological rigor.
2. **Explicit Two-Stage Story ("Prediction" + "Explanation"):**
   - **Stage 1 (Prediction):** Predict `recommended` strictly from text (`Review_Title` + `Review`) + context metadata (`airline`, `cabin_type`, `traveller_type`, `verified` in Task 1 models; `route` and `aircraft` retained in the canonical schema). Compare Majority → Airline Rate → Metadata Bias → Airline-Segment Latent Factor → TF-IDF + Logistic Regression → Hybrid Model. *(Note: `TfidfVectorizer(..., stop_words="english")` removes negation words such as `"not"`, `"no"`, and `"never"`, a documented representation limitation.)*
   - **Stage 2 (Driver Attribution & Error Analysis):** Use `TfidfRatingRegressor` (`overall_rating` 1–9, clipped to `[1, 9]`) and the **7 numeric sub-ratings** (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) to model *which service aspects are most strongly associated with recommendations* across segments (`Economy Class` vs. `Business Class`/`First Class`; `Business` vs. Leisure), and inspect **disagreement cases** (high sub-ratings yet `recommended=0`, or low sub-ratings yet `recommended=1`).
3. **Course-Grounded Formulations:**
   - Write out the exact loss functions in the notebook and slides:
     - Logistic Regression with L2 regularization:
       $$\min_w \sum_{i=1}^N \log\big(1 + \exp(-y_i' (w^\top x_i + b))\big) + \lambda \|w\|_2^2, \quad y_i' \in \{-1, +1\}$$
     - Ridge Regression for `overall_rating`:
       $$\min_w \sum_{i=1}^N (y_i - w^\top x_i - b)^2 + \lambda \|w\|_2^2$$
     - Bias + Latent Factor interaction for `(airline a, segment s)` or `(airline a, route r)`:
       $$\hat{r}_{a,s} = \alpha + \beta_a + \beta_s + \gamma_a^\top \gamma_s$$
       optimized with L2 regularization over observed `(airline, segment)` interactions.

---

## 3. Data Leakage & Preprocessing Checklist (`Airline_review.csv`)

Before finalizing any metrics, verify all of these in `workbook.ipynb`:
- [x] **No rating leakage in Task 1:** `overall_rating` (`1–9` numeric, `'n'` → NaN) and all 7 sub-ratings (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) are **excluded** via `select_task1_dataframe(..., include_target=True)` and verified inside Task 1 `.fit()` methods via `assert_no_task1_leakage(..., allow_target=True)`.
- [x] **Verified flag & text prefix handling:** `Airline_review.csv` includes an explicit `Verified` boolean (`12,317` verified vs. `10,729` not verified after deduplication), and `data_loader.py` also strips any residual `"Trip Verified |"` / `"Not Verified |"` prefix from `Review` so it cannot act as a spurious TF-IDF token.
- [x] **Date parsing completeness:** `Review Date` contains ordinal suffixes (`1st`, `2nd`, `3rd`, `11th`); `data_loader.py` strips ordinal suffixes before parsing, achieving `0` missing dates across `23,046` rows (`2002-01-06` to `2023-07-27`).
- [x] **Vectorizer fit on train only:** `TfidfVectorizer.fit_transform(X_train)` and `.transform(X_val)` / `.transform(X_test)` — never fit on the full dataset.
- [x] **Missing sub-ratings handling:** In `Airline_review.csv`, `wifi_connectivity` (`74.3%`), `inflight_entertainment` (`53.0%`), `food_beverages` (`37.1%`), and `ground_service` (`20.3%`) have substantial missingness. Documented in EDA and handled explicitly via `MissingIndicator` + median imputation in Task 2 (`analyze_subrating_drivers`).
- [x] **Exact & review-body duplicates:** `data_loader.py` deduplicates on both `(airline, full_text)` (`23,171` → `23,049`) and `(airline, review_text)` (`23,049` → `23,046`) before splitting so identical review bodies do not cross splits.

---

## 4. Related Work Starting Points (For Section 5)

Use these real literature themes (verify exact citations/numbers you cite when writing Section 5):
1. **Multi-Aspect Review Modeling & Aspect Weighting:**
   - *McAuley, Leskovec, & Jurafsky (ICDM 2012 / RecSys)* — *Learning Attitudes and Attributes from Multi-Aspect Reviews* (BeerAdvocate/RateBeer multi-aspect ratings vs. overall ratings and review text; directly relevant from CSE 158/258!).
   - *Wang, Lu, & Zhai (KDD 2010)* — *Latent Aspect Rating Analysis on Review Text Data (LARA)* (inferring aspect weights and ratings from review text on hotel/service reviews).
2. **Airline & Service Quality Studies:**
   - Prior academic papers using historical `airlinequality.com` / airline review corpora (e.g., *Sezgen, Mason, & Mayer 2019*, *Journal of Air Transport Management*; *Lucini et al. 2020*; *Brochado et al. 2019*) commonly find via LDA/regression/XGBoost that **cabin staff service** and **value for money** dominate overall satisfaction across full-service carriers, whereas **seat comfort / fees / delays** dominate low-cost carrier complaints, and Business-class passengers weight lounge/ground/seat comfort differently from Economy passengers.
3. **Text vs. Metadata / Bias Baselines in Recommender Systems:**
   - *Koren, Bell, & Volinsky (2009)* — *Matrix Factorization Techniques for Recommender Systems* (user/item biases + latent factors).
   - *McAuley & Leskovec (RecSys 2013)* — *Hidden Factors and Hidden Topics (HFT)* (combining latent rating factors with review text topics).

---

## 5. Submission Verification Rules (From Assignment 2 PDF pp. 4–5)

The Gradescope autograder checks:
1. `workbook.html` exists and starts with `<!DOCTYPE html>` (must be an actual HTML export, not a renamed `.ipynb`).
2. `video_url.txt` exists and contains one line:
   - Either a public YouTube URL (`youtube.com/watch?v=...` or `youtu.be/...`), **or**
   - A Google Drive share URL (`https://drive.google.com/file/d/FILE_ID/view?usp=drive_link` or `https://drive.google.com/uc?export=download&id=FILE_ID`) that is downloadable without sign-in, `> 1 MB`, and detected by `python-magic` as `video/mp4`.

Run `python scripts/verify_submission.py` before uploading to Gradescope.

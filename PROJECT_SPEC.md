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
5. **Discussion of Related Work:** How Skytrax or similar multi-aspect review datasets were used before, how prior work approached similar tasks, and how our results compare.

### Rubric Scale (per section)
* **0:** Not covered.
* **1:** Covered, but contains errors, hard to understand, presentation doesn't match code, or *appears automatically generated*.
* **2:** Superficial; missing key elements or comparisons.
* **3:** Minimally acceptable; essential elements covered without much detail.
* **4:** Feature-complete; results "make sense" (or negative results are explained), explains metric tradeoffs, clear and easy to follow *(most common grade)*.
* **5:** Above-and-beyond; particularly thorough, interesting/novel approach, or clear excellence *(our target)*.

---

## 2. How to Hit 5/5 in Every Section on Skytrax Reviews

1. **Zero-Leakage Discipline + Temporal Split:**
   - Many public Kaggle notebooks accidentally leak `overall_rating` or sub-ratings when predicting `recommended` from text, inflating AUC artificially. Explicitly proving **both** random stratified split *and* **temporal split** (e.g., pre-2022 train vs. 2022+ test) immediately signals rigor to peer graders.
2. **Explicit Two-Stage Story ("Prediction" + "Explanation"):**
   - **Stage 1 (Prediction):** Predict `recommended` strictly from text + pre-flight metadata (`airline`, `cabin_type`, `traveller_type`, `route`, `aircraft`). Compare Majority → Airline Rate → Metadata Bias → TF-IDF + Logistic/Ridge → Latent Factor / Hybrid Model.
   - **Stage 2 (Driver Attribution & Error Analysis):** Use the 6 numeric sub-ratings to model *which service aspect drives recommendations* across segments (Economy vs. Business/First; Business vs. Leisure), and inspect **disagreement cases** (high sub-ratings yet `recommended=0`, or low sub-ratings yet `recommended=1`) via text n-grams!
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

## 3. Data Leakage & Preprocessing Checklist

Before finalizing any metrics, verify all of these in `workbook.ipynb`:
- [ ] **No rating leakage in Task 1:** `overall_rating` and the 6 sub-ratings (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `value_for_money`) are **dropped** from `X` in Task 1.
- [ ] **Boilerplate text scrubbing (check your specific Kaggle CSV!):** Some Skytrax scrapes begin `review_text` with `"✅ Trip Verified |"` or `"Not Verified |"`. Either extract `verified` as an explicit boolean feature and strip the prefix from text, or confirm how it behaves—don't accidentally let `"Trip Verified"` act as a spurious TF-IDF artifact without mentioning it!
- [ ] **Vectorizer fit on train only:** `TfidfVectorizer.fit_transform(X_train)` and `.transform(X_val)` / `.transform(X_test)` — never fit on the full dataset.
- [ ] **Missing sub-ratings handling:** `inflight_entertainment` and `ground_service` are frequently missing (especially on short-haul / older reviews). Document missingness rates in EDA and handle explicitly (indicator column + median/airline-mean imputation in Task 2, never drop 50% of rows silently).
- [ ] **Exact duplicates:** Deduplicate identical `(airline, date, review_text)` rows before splitting so duplicates don't leak across train and test.

---

## 4. Related Work Starting Points (For Section 5)

Use these real literature themes (verify exact citations/numbers you cite when writing Section 5):
1. **Multi-Aspect Review Modeling & Aspect Weighting:**
   - *McAuley, Leskovec, & Jurafsky (ICDM 2012 / RecSys)* — *Learning Attitudes and Attributes from Multi-Aspect Reviews* (BeerAdvocate/RateBeer multi-aspect ratings vs. overall ratings and review text; directly relevant from CSE 158/258!).
   - *Wang, Lu, & Zhai (KDD 2010)* — *Latent Aspect Rating Analysis on Review Text Data (LARA)* (inferring aspect weights and ratings from review text on hotel/service reviews).
2. **Skytrax & Airline Service Quality Studies:**
   - Prior academic papers using Skytrax reviews (e.g., *Sezgen, Mason, & Mayer 2019*, *Journal of Air Transport Management*; *Lucini et al. 2020*; *Brochado et al. 2019*) commonly find via LDA/regression/XGBoost that **cabin staff service** and **value for money** dominate overall satisfaction across full-service carriers, whereas **seat comfort / fees / delays** dominate low-cost carrier complaints, and Business-class passengers weight lounge/ground/seat comfort differently from Economy passengers.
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

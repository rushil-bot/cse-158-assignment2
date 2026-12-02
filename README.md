# CSE 158 / 258 Assignment 2 — What Actually Drives Airline Recommendations?

> **Predictive Modeling & Aspect-Driven Recommendation Analysis on Kaggle Airline Reviews (`juhibhojani/airline-reviews`)**

This repository contains the project scaffold, documentation, and starter boilerplate for **CSE 158/258 Assignment 2** (Group Project, up to 4 members). Everything is structured so you can immediately create GitHub Issues for your team, download the dataset into `dataset/`, iterate in `src/` and `notebooks/workbook.ipynb`, and export a clean `workbook.html` + ~20-minute presentation.

---

## 1. Problem Overview & Research Questions

Passengers left thousands of detailed reviews on **[airlinequality.com](https://airlinequality.com)** (now defunct), archived in the Kaggle **[Airline Reviews](https://www.kaggle.com/datasets/juhibhojani/airline-reviews)** dataset (`Airline_review.csv`: **23,171 raw rows / 23,046 deduplicated rows** across `(airline, full_text)` and `(airline, review_text)`, **497 airlines**, **2002–2023**). Each review scores airlines across **7 service dimensions** (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) alongside free-text reviews, flight metadata (`airline`, `cabin_type`, `traveller_type`, `route`, `aircraft`, `verified`), an `Overall_Rating` (`1–9`, or `'n'` when missing), and a final binary `Recommended` decision (`yes` / `no`).

### Core Predictive Tasks
We frame two complementary predictive tasks (with strict rating-exclusion separation):

1. **Primary Task — Rating-Excluded Retrospective Recommendation Prediction (`recommended` $\in \{0, 1\}$, 33.83% positive):**
   * **Goal:** Predict whether a passenger recommends the airline using **only** information from their flight context (`airline`, `cabin_type`, `traveller_type`, `verified` used in linear/hybrid metadata models; `route` and `aircraft` retained in the canonical schema for EDA/extensions) and their **review text** (`Review_Title` + `Review`)—*excluding* `Overall_Rating` and the 7 numeric sub-ratings to prevent post-hoc score leakage. (*Note:* Because scikit-learn's `TfidfVectorizer(..., stop_words="english")` removes negation words such as `"not"`, `"no"`, and `"never"`, bag-of-words n-grams have limited negation sensitivity.)
   * **Why it matters:** Tests how well NLP representations (TF-IDF, n-grams, and domain lexicon counts) + context biases predict recommendation labels compared to metadata-only or latent-factor baselines under both random stratified and chronological temporal splits.

2. **Secondary Task — Sub-Rating Driver & Segment Shift Analysis (and `overall_rating` Regression):**
   * **Goal:** Regress `overall_rating` (1–9, clipped to `[1, 9]`) from text via `TfidfRatingRegressor`, and quantify how each of the **7 service sub-ratings** (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) is *associated* with `recommended`—and how those associations shift across **Cabin Type** (`Economy Class` vs. `Business Class` / `First Class` / `Premium Economy`) and **Traveller Type** (`Business` vs. `Solo Leisure` / `Couple Leisure` / `Family Leisure`), plus whether **text residuals** capture pain points (e.g., delays, lost baggage, hidden fees) missed by numeric sub-ratings.
   * **Why it matters:** Provides clear observational interpretability and diagnostic error analysis (distinct from causal effects).

---

## 2. Dataset Setup (`juhibhojani/airline-reviews`)

* **Canonical Dataset URL:** [https://www.kaggle.com/datasets/juhibhojani/airline-reviews](https://www.kaggle.com/datasets/juhibhojani/airline-reviews)
* **Archive / File:** `airlinereviews.zip` → `Airline_review.csv` (`23,171` raw rows, `20` columns; `23,046` deduplicated rows across `497` airlines, `2002-01-06` to `2023-07-27`).

> **Team Prerequisite (Every Member):** Raw data files (`Airline_review.csv`, `dataset/*.csv`, `dataset/*.zip`) are excluded by `.gitignore`, so **each team member must download the dataset locally** before working on any issue so everyone evaluates on the exact same splits.

### Step-by-Step Download Instructions
1. **Download from Kaggle:**
   - **Option A (Kaggle Web UI — easiest):**
     1. Visit [https://www.kaggle.com/datasets/juhibhojani/airline-reviews](https://www.kaggle.com/datasets/juhibhojani/airline-reviews).
     2. Click **Download** to get `airlinereviews.zip` (or `archive.zip`).
     3. Place `Airline_review.csv` (or the `.zip`) inside `dataset/` or at the repository root (`find_dataset_csv()` checks `dataset/` first and falls back to `./Airline_review.csv`).
   - **Option B (Kaggle CLI):**
     ```bash
     kaggle datasets download -d juhibhojani/airline-reviews -p dataset --unzip
     ```
2. **Verify locally (after installing dependencies in Section 5):**
   ```bash
   python scripts/run_smoke_test.py
   ```
   Confirm the output begins with `[Data] Found real dataset: ... Airline_review.csv` (and **not** `Using synthetic airline reviews`), with `Rows: 23046 | Positive rate (recommended=1): 0.338`.

### Canonical Schema & Observed Column Mapping (`Airline_review.csv`)
`src/data_loader.py` maps the 20 raw columns from `Airline_review.csv` into standardized names:

| Standard Column | Raw Column in `Airline_review.csv` | Type / Notes | Role |
|---|---|---|---|
| `airline` | `Airline Name` | Categorical (`497` unique) | Item / Provider (Task 1 metadata) |
| `review_title` | `Review_Title` | Text | Input feature (Task 1) |
| `review_text` | `Review` | Text | Input feature (Task 1) |
| `verified` | `Verified` | `verified` (12,317) / `not_verified` (10,729) | Context feature (Task 1 metadata) |
| `traveller_type` | `Type Of Traveller` | Categorical (5 buckets incl. `Unknown`) | Segment / Context (Task 1 metadata) |
| `cabin_type` | `Seat Type` | Categorical (5 buckets incl. `Unknown`) | Segment / Context (Task 1 metadata) |
| `route` | `Route` | Categorical (`13,327` unique) | Schema / EDA (excluded from default `cat_cols`) |
| `aircraft` | `Aircraft` | Categorical (`1,024` unique) | Schema / EDA (excluded from default `cat_cols`) |
| `date_parsed` / `year` | `Review Date` | Parsed Date (`2002-01-06` to `2023-07-27`, 0 NaT) | Temporal split & drift |
| `seat_comfort` | `Seat Comfort` | Numeric 1–5 (`17.5%` missing) | Sub-rating (Task 2 only!) |
| `cabin_service` | `Cabin Staff Service` | Numeric 1–5 (`18.0%` missing) | Sub-rating (Task 2 only!) |
| `food_beverages` | `Food & Beverages` | Numeric 1–5 (`37.1%` missing) | Sub-rating (Task 2 only!) |
| `inflight_entertainment` | `Inflight Entertainment` | Numeric 1–5 (`53.0%` missing) | Sub-rating (Task 2 only!) |
| `ground_service` | `Ground Service` | Numeric 1–5 (`20.3%` missing) | Sub-rating (Task 2 only!) |
| `wifi_connectivity` | `Wifi & Connectivity` | Numeric 1–5 (`74.3%` missing) | Sub-rating (Task 2 only!) |
| `value_for_money` | `Value For Money` | Numeric 1–5 (`4.2%` missing) | Sub-rating (Task 2 only!) |
| `overall_rating` | `Overall_Rating` | Numeric `1–9` (`22,298` valid, `748` `'n'` → NaN) | Target (Task 2) / Leak in Task 1 |
| `recommended` | `Recommended` | Binary (`yes`→`1`: 7,797; `no`→`0`: 15,249) | **Primary Target (Task 1)** |

*(Raw columns `Unnamed: 0` and `Date Flown` are omitted from canonical model features; `Review Date` is used for `date_parsed` because it has 0 missing values, whereas `Date Flown` has 3,754 missing values.)*

> **CRITICAL ANTI-LEAKAGE RULE:**
> Never include `overall_rating` or any of the 7 numeric sub-ratings as input features when evaluating **Task 1 (Text + Metadata → `recommended`)**, because users assign those scores simultaneously at review time. Keep Task 1 (predictive text/context) and Task 2 (diagnostic sub-rating driver analysis) strictly separated in code, tables, and slides!

---

## 3. Course Alignment & Models (CSE 158 / 258)

Per the Assignment 2 spec, even if you experiment with external models (e.g., DistilBERT, Sentence-Transformers, LightGBM), you **must** implement models from CSE 158/258 as baselines/comparison points:

1. **Trivial / Popularity Baselines:**
   - Global majority class (`recommended` rate) & per-airline historical recommendation rate.
2. **CSE 158/258 Linear & Bias Models:**
   - Airline + Cabin + Traveller-Type Bias Logistic/Ridge Regression (analogous to $\alpha + \beta_u + \beta_i$).
   - Bag-of-Words / **TF-IDF** (unigrams + bigrams) + L2-regularized Logistic Regression & Ridge Regression.
3. **CSE 158/258 Latent Factor / Interaction Models:**
   - Regularized **Latent Factor / SVD-style interaction model** over `(airline, segment)` or `(airline, route)` pairs for rating/recommendation prediction, tested especially on sparse/cold-start routes.
4. **Hybrid & Beyond-Course Models ("Above and Beyond"):**
   - **Hybrid Model:** Combined Metadata Bias + TF-IDF text + engineered airline-pain-point lexicon features (delays, baggage, legroom, crew, refund).
   - **Segment-Stratified Interaction Model:** Separate/interaction weights showing how drivers change for Economy vs. Business/First or Business vs. Leisure travelers.
   - *(Optional Stretch)* Pretrained text embeddings (`sentence-transformers`) or LightGBM on tabular + SVD-text features.

### Evaluation Metrics
- **Primary (Binary `recommended`):** ROC-AUC, PR-AUC (important if imbalanced), Accuracy, Macro-F1, and Log Loss (calibration).
- **Secondary (`overall_rating` regression):** RMSE / MSE and MAE, plus $R^2$.
- **Stratified Validity Checks:** Slice performance by `cabin_type`, `traveller_type`, airline size (popular vs. long-tail airlines), and temporal split (train on earlier years, test on recent years).

---

## 4. Repository Structure

```text
assignment2/
├── README.md                  # You are here: full project guide & issue backlog
├── PROJECT_SPEC.md            # Detailed Assignment 2 rubric, math, verification, & related work notes
├── requirements.txt           # Minimum Python dependencies (scikit-learn>=1.4 for root_mean_squared_error)
├── requirements-lock.txt      # Exact pinned environment lockfile from .venv
├── .gitignore
├── dataset/                   # Put downloaded Skytrax CSV(s) here (or Airline_review.csv at repo root)
├── notebooks/
│   ├── workbook.original_backup.ipynb  # Preserved original team notebook backup
│   └── workbook.ipynb                  # Master notebook (5 required sections) -> export to submission/workbook.html
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # CSV auto-discovery, schema normalization, masking, leakage guards, splits
│   ├── baselines.py           # Majority, airline-rate, metadata-bias, and TF-IDF + Logistic/Ridge baselines
│   ├── models.py              # Hybrid model, airline-segment latent factor model, sub-rating driver analysis
│   └── evaluate.py            # Metrics (incl. ECE/Brier), bootstrap CIs, calibration, subgroup checks, plots
├── scripts/
│   ├── run_smoke_test.py      # Quick end-to-end check on synthetic data (or real CSV if present)
│   ├── run_full_experiments.py # Reproducible suite exporting models/*.csv, models/*.json, and figures/*.png
│   ├── build_notebook.py      # Rebuilds notebooks/workbook.ipynb deterministically
│   └── verify_submission.py   # Validates submission/workbook.html & submission/video_url.txt per Gradescope checks
├── figures/                   # Saved PNG charts for notebook & presentation slides (14 figures)
├── models/                    # Saved metrics CSVs and experiment_summary.json
├── presentation/              # Slide deck, speaker notes, ~20-minute video outline
└── submission/                # Final deliverables: workbook.html & video_url.txt
```

---

## 5. How to Set Up & Run

### 1. Environment Setup
From the repository root:
```bash
# Optional: create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Or for exact reproducibility with the audited environment:
# pip install -r requirements-lock.txt
```
*(Note: `scikit-learn>=1.4` is required for `root_mean_squared_error` in `src/evaluate.py`.)*

### 2. Run the Smoke Test & Full Experiment Suite
```bash
python scripts/run_smoke_test.py
python scripts/run_full_experiments.py
```
If no CSV is present, `run_smoke_test.py` falls back to synthetic reviews; when `Airline_review.csv` is in `dataset/` or the repo root, both scripts run on the full `23,046`-row dataset. `run_full_experiments.py` exports all CSV/JSON tables to `models/` and all charts to `figures/`.

### 3. Rebuild, Execute & Export the Master Notebook
```bash
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/workbook.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to html notebooks/workbook.ipynb --output-dir submission --output workbook
```

### 4. Verify Submission Deliverables
Place your Google Drive (public `.mp4`) or YouTube URL in `submission/video_url.txt` (single line), then run:
```bash
python scripts/verify_submission.py
```
This checks the same conditions described in the Assignment 2 specification (`<!DOCTYPE html>` header in `workbook.html`, valid YouTube or downloadable Google Drive `video/mp4` > 1 MB).

---

## 6. Assignment 2 Deliverables & Rubric Checklist

From `158 _ 258 2026 Assignment 2.pdf` (**29 marks total**; **NO late submissions**; due tentatively **Tuesday of Week 10**, peer grading in **Week 11**):
- **Deliverables:**
  1. `workbook.html` — Clean, readable Jupyter notebook exported as HTML (peer graders will NOT run your code).
  2. `video_url.txt` — Single line with public YouTube link or Google Drive `"Anyone with the link"` `.mp4` link (> 1 MB, `video/mp4`).
  3. **Presentation (~20 min, stay within ±10%):** Mix of slides + code walkthrough covering all **5 required sections** (5 marks each = 25 marks):
     1. Predictive Task Identification & Evaluation Setup
     2. EDA, Data Collection & Pre-processing
     3. Modeling (ML Formulation, Tradeoffs, Code Walkthrough)
     4. Evaluation (Metrics Justification, Baselines Comparison, Plots/Tables)
     5. Discussion of Related Work
  4. **Peer Grading (4 marks):** Submit `responses.txt` during Week 11.

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the exact 0–5 rubric, related-work citations to explore, and detailed modeling equations.

---

## 7. Git Workflow: Conventional Commits & PR Titles

To keep git history clean across all team members, follow **Conventional Commits** for **both commit messages and Pull Request (PR) titles**:

```text
<type>(<scope>): <short imperative description>
```

### Allowed Types & Recommended Scopes
- **Types:**
  - `feat`: new model, feature, evaluation plot, notebook section, or script capability
  - `fix`: bug fix, leakage fix, schema parsing fix, or broken export/plot fix
  - `docs`: `README.md`, `PROJECT_SPEC.md`, markdown explanations, or related-work writeup
  - `refactor`: code cleanup/restructuring with no behavior change
  - `test`: smoke tests or validation/submission checks
  - `chore`: dependencies, `.gitignore`, repo maintenance, or figure/model artifacts
- **Scopes (optional but encouraged):** `data`, `eda`, `baselines`, `models`, `eval`, `notebook`, `presentation`, `scripts`, `docs`

### Commit & PR Title Examples
- `feat(data): lock temporal split cutoff and verify column aliases`
- `feat(baselines): tune TF-IDF and Metadata Bias hyperparameters on val set`
- `feat(models): add overall_rating Ridge driver analysis across cabins`
- `fix(data): prevent duplicate review leakage across stratified splits`
- `docs(notebook): add Section 5 related work comparison`
- `chore(submission): export verified workbook.html and video_url.txt`

### PR & Branch Guidelines
- **PR Titles:** Must match `<type>(<scope>): <short imperative description>` (this also keeps squash-merge commits consistent on `main`).
- **Branch Names:** Use `<type>/<issue-id>-short-slug` (e.g., `feat/3-tune-baselines`, `fix/1-date-parsing`).
- **Issue Linking:** Include `Closes #<issue_number>` (or `Part of #<issue_number>`) in the PR body so GitHub Issues/Sub-issues update automatically on merge.

---

## 8. Ready-to-Assign GitHub Issues / 2–3 Day Team Plan

Copy or tell your coding agent in this repo to turn these into GitHub Issues for a 3–4 person team over 2–3 days:

### Milestone 1 (Day 1 Morning): Canonical Data Spec & EDA
*(Prerequisite before starting issues: every teammate clones the repo, installs `requirements.txt`, and downloads `juhibhojani/airline-reviews` into `dataset/` per Section 2.)*
* **Issue #1 — Dataset Audit & Canonical Split Locking (`src/data_loader.py`)** *(Completed)*
  * Verified `load_airline_reviews_dataset()` on `Airline_review.csv` (`23,171` raw / `23,046` deduplicated rows across `(airline, full_text)` and `(airline, review_text)`, `0` missing `date_parsed` values, `Overall_Rating` `'n'` → `NaN`).
  * Locked down canonical `stratified` (`14,979` / `3,457` / `4,610`, `33.83%`–`33.84%` pos) and `temporal` (`14,980` [`38.77%` pos] / `3,457` [`25.77%` pos] / `4,609` [`23.84%` pos]) splits in `make_splits()` (zero exact `review_text` cross-split overlap and stripped Task 1 DataFrames via `select_task1_dataframe(..., include_target=True)`).
* **Issue #2 — Exploratory Data Analysis & Visuals (`notebooks/workbook.ipynb`, `figures/`)** *(Completed)*
  * Generated summary tables & plots: recommendation rate by airline (top/bottom 15 among airlines with $\ge 30$ reviews), by `cabin_type`, by `traveller_type`, review length distributions, sub-rating missingness (`wifi_connectivity` 74.3%, `inflight_entertainment` 53.0%, etc.), and year-over-year recommendation drift (`2002–2023`, noting the drop from `33.83%` overall to `23.84%` in the newest temporal test split).

### Milestone 2 (Day 1 Afternoon – Day 2): Modeling & Baselines
* **Issue #3 — CSE 158/258 Baselines (`src/baselines.py`)**
  * Implement & tune validation hyperparameters for: (1) Majority & Airline-Rate baseline, (2) Metadata Bias Logistic/Ridge model (`airline + cabin + traveller_type`), and (3) TF-IDF (1–2 grams, `min_df`, `C`) + Logistic Regression / Ridge.
* **Issue #4 — Latent Factor & Hybrid Models (`src/models.py`)**
  * Implement: (1) Regularized Latent Factor / Matrix Factorization model for `(airline, traveller_segment)` / `(airline, route)` rating & recommendation prediction, and (2) Hybrid Metadata + TF-IDF + Aviation Domain Lexicon model (delays, baggage, legroom, customer service, fees).
  * *(Optional Stretch)* Issue #4b: Pretrained Sentence-Transformer / LightGBM comparison.
* **Issue #5 — Sub-Rating Driver & Segment Shift Analysis (`src/models.py`, `src/evaluate.py`)**
  * Quantify feature importance / standardized coefficients of the 7 sub-ratings (`seat_comfort`, `cabin_service`, `food_beverages`, `inflight_entertainment`, `ground_service`, `wifi_connectivity`, `value_for_money`) on `recommended` and `overall_rating`, comparing **Business vs. Economy** and **Business vs. Leisure** travelers, plus text-residual error analysis (when do 4–5 star sub-ratings still result in `recommended=0`, or vice versa?).

### Milestone 3 (Day 2 Evening – Day 3): Evaluation, Related Work, Notebook & Video
* **Issue #6 — Comprehensive Evaluation & Error Analysis (`src/evaluate.py`, `figures/`)**
  * Produce final comparison tables (ROC-AUC, PR-AUC, F1, Accuracy, LogLoss), ROC/PR curves, calibration plots, top positive/negative n-grams, and worst false-positive / false-negative case studies.
* **Issue #7 — Related Work & Finalize `workbook.ipynb` → `workbook.html`**
  * Write Section 5 (prior papers/benchmarks on `airlinequality.com` / TripAdvisor / multi-aspect review mining & airline satisfaction), polish markdown explanations, embed saved figures/tables cleanly, and export `submission/workbook.html`.
* **Issue #8 — 20-Minute Presentation Slides, Recording & Verification (`presentation/`, `submission/`)**
  * Divide the 5 sections (~3–4 min per section) across team members, record a ~20-min MP4 walkthrough (slides + `workbook.html`), upload to Google Drive/YouTube, create `submission/video_url.txt`, and pass `python scripts/verify_submission.py`.

# Team Handoff Guide — CSE 158 Assignment 2

**Project:** *What Actually Drives Airline Recommendations?*  
**Status:** Technical code, notebook (`notebooks/workbook.ipynb`), HTML deliverable (`submission/workbook.html`), figures, and metrics are **verified and ready**. Presentation recording, video link creation, and Week 11 peer grading remain **pending human/team completion**.

---

## 1. Concise Summary of the Enhanced Project

Starting from the team's existing scaffold (`src/`, `notebooks/workbook.original_backup.ipynb`), this project delivers a complete, reproducible, 5-section empirical study on the Kaggle **Airline Reviews** corpus (`23,171` raw → `23,046` deduplicated reviews across `497` airlines, `2002–2023`):
- **Task 1 (Rating-Excluded Classification):** Predicts `recommended` (`0/1`) from review text + flight metadata (`airline`, `cabin_type`, `traveller_type`, `verified`) while strictly excluding `overall_rating` and all 7 numeric sub-ratings.
- **Task 2 (Regression & Diagnostic Driver Attribution):** Regresses `overall_rating` (1–9) from text (`TF-IDF + Ridge`) and models how the 7 service sub-ratings relate to recommendation across cabin and traveller segments using missingness indicators + bivariate collinearity checks.
- **Core Empirical Findings:**
  1. `Hybrid` (`0.9736` ROC-AUC) outperforms `TF-IDF + LR` (`0.9639`) and metadata baselines (`0.737–0.782`) on stratified splits, **but under chronological future testing (`2023-02..2023-07`), metadata baselines degrade sharply (`Metadata Bias` `0.780 → 0.616`), with plausible contributors including `47` unseen airlines (`60.6%` of test rows), class-prevalence shift (`38.8% → 23.8%`), and post-2020 drift**, while `TF-IDF + LR` (`0.9712`) and `Hybrid` (`0.9709`) show no statistically detectable ROC-AUC difference under review-level bootstrap (`95% CI [-0.0013, +0.0018]`).
  2. Handcrafted domain/lexicon features add virtually no gain over 20k TF-IDF (`Without Domain` `0.9740`, `Δ = +0.0004`, 95% CI `[-0.0003, +0.0010]`), and validation-fitted Platt scaling cuts ECE to `0.0064–0.0065`.
  3. Masking explicit recommendation templates (`574` test rows) reduces `TF-IDF + LR` subset ROC-AUC by only `0.0013` (`0.9872 → 0.9859`), showing low sensitivity to those targeted phrases (while English stop-word removal drops negation words `"not"`, `"no"`, `"never"` and `90` test rows retain non-template `\brecommend`).
  4. `value_for_money` (`r = 0.82–0.88`), `ground_service` (Economy), and `cabin_service` (Business/First) show the strongest observational associations with recommendations.

---

## 2. New Experiments & Technical Contributions Added

- **Methodological Audit Fixes:** Deduplicated `(airline, review_text)` (`23,049 → 23,046`) to eliminate cross-split identical review bodies; added root CSV fallback in `find_dataset_csv()` and `/Airline_review.csv` to `.gitignore`; stripped Task 1 splits via `select_task1_dataframe(..., include_target=True)` and enforced `assert_no_task1_leakage()` inside Task 1 `.fit()`; tuned all hyperparameters strictly on `val_df`; matched `max_features=20,000` across text models; clipped regression predictions to `[1, 9]`; added `MissingIndicator` features and bivariate correlations in Task 2.
- **Chronological Temporal Generalization & `overall_rating` Regression:** Full 6-model temporal evaluation + `TF-IDF + Ridge` regression (`R² = 0.4692` stratified, `0.4022` temporal).
- **8-Variant Feature Ablation + 1,000-Sample Review-Level Paired Bootstrap CIs:** Controlled feature-group comparison (`models/ablation_results.csv`, `models/temporal_ablation_results.csv`), noting the review-level independence assumption.
- **Calibration, Error Analysis & 6-Dimension Subgroups:** Validation-only Platt/Isotonic calibration, confusion matrix & error themes, `Unknown` cabin accuracy paradox (`96.4%` acc vs. `12.5%` recall), and Long-Tail airline cold-start uplift (`0.984` vs. `0.656`).
- **Recommendation-Language Masking Experiment (`Section 4E`):** Whitespace deletion of explicit recommendation/boycott templates across `Orig->Orig`, `Orig->Masked`, and `Masked->Masked`.
- **Verified Related Work (`Section 5`):** 7 peer-reviewed studies verified via Crossref/OpenAlex/Semantic Scholar DOIs.

---

## 3. Inventory of Modified & New Files

- **Preserved Untouched:** `notebooks/workbook.original_backup.ipynb`, `158 _ 258 2026 Assignment 2.pdf`, `Airline_review.csv`.
- **Original Files Modified:**
  - `.gitignore`, `requirements.txt`, `README.md`, `PROJECT_SPEC.md`
  - `src/__init__.py`, `src/data_loader.py`, `src/baselines.py`, `src/models.py`, `src/evaluate.py`
  - `scripts/run_smoke_test.py`
  - `notebooks/workbook.ipynb` (rebuilt via `scripts/build_notebook.py` and executed cleanly)
- **New Files Added:**
  - `requirements-lock.txt` (exact pinned environment lockfile from `.venv`)
  - `scripts/run_full_experiments.py`, `scripts/build_notebook.py`
  - `models/*.csv` (14 CSV tables) and `models/experiment_summary.json`
  - `figures/*.png` (14 saved PNGs, including 10 new modeling/evaluation charts)
  - `submission/workbook.html`
  - `CONTRIBUTION_PLAN.md`, `RESEARCH_ENHANCEMENTS.md`, `RESULTS_SUMMARY.md`, `PRESENTATION_GUIDE.md`, `FINAL_REVIEW.md`, `TEAM_HANDOFF.md`

---

## 4. Reproducing the Results

1. **Dataset Placement:** Keep `Airline_review.csv` either in the repository root (`./Airline_review.csv`) or inside `dataset/Airline_review.csv` (`find_dataset_csv()` automatically checks `dataset/` first, then root). Both paths are ignored by `.gitignore`.
2. **Environment Setup:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   # Or for exact reproducibility with the audited environment:
   # pip install -r requirements-lock.txt
   ```
   *(Requires `scikit-learn>=1.4` for `root_mean_squared_error`.)*
3. **Run Smoke Test & Full Experiments:**
   ```bash
   python scripts/run_smoke_test.py
   python scripts/run_full_experiments.py
   ```
4. **Rebuild, Execute & Export Notebook:**
   ```bash
   python scripts/build_notebook.py
   jupyter nbconvert --to notebook --execute --inplace notebooks/workbook.ipynb --ExecutePreprocessor.timeout=600
   jupyter nbconvert --to html notebooks/workbook.ipynb --output-dir submission --output workbook
   ```
5. **Verify Submission (once `submission/video_url.txt` is added):**
   ```bash
   python scripts/verify_submission.py --verify-remote
   ```

---

## 5. Git Integration & Potential Merge Conflicts

Because this workspace arrived as a ZIP archive (no `.git` directory), **do not blindly overwrite a teammate's branch**. Watch for merge conflicts in:
1. **`notebooks/workbook.ipynb` (High conflict risk):** Jupyter JSON conflicts are painful to resolve manually. Always treat `scripts/build_notebook.py` as the source of truth rather than hand-merging `.ipynb` JSON.
2. **`src/data_loader.py`, `src/models.py`, `src/evaluate.py` (Medium risk):** If teammates added new models (e.g., DistilBERT, LightGBM, or custom plots) on GitHub, keep our anti-leakage, `deduplicate_review_text=True`, `MissingIndicator`, and `evaluate.py` metrics/plot functions while integrating their model classes cleanly.
3. **`figures/*.png`, `models/*.csv`, `submission/workbook.html` (Binary/generated artifacts):** Regenerate these after merging code rather than resolving binary conflicts.

### Recommended Integration Procedure (Preserving Groupmate Work)
1. Clone/pull the latest GitHub `main` branch in a separate clean directory and create a feature branch (`git checkout -b feat/audited-enhancements`).
2. Compare `src/` and `notebooks/workbook.ipynb` on `main` against `notebooks/workbook.original_backup.ipynb` (`diff` / `nbdime`) to see every commit teammates added since the ZIP snapshot.
3. Merge `src/` updates first (preserving any new teammate models/features alongside our audit fixes), run `python scripts/run_smoke_test.py` and `python scripts/run_full_experiments.py`.
4. Port any new teammate notebook cells/analyses into `scripts/build_notebook.py`, regenerate + execute `notebooks/workbook.ipynb`, and re-export `submission/workbook.html`.
5. Have a teammate review the PR before merging to `main` (do not push unreviewed force-pushes).

---

## 6. Clear Status Split (Completed vs. Pending)

### Completed (Verified in Workspace)
- [x] Full technical audit, leakage & duplicate-body fixes, validation tuning, and matched vocabularies
- [x] Reproducible experiment suite (`scripts/run_full_experiments.py`, `models/`, `figures/`)
- [x] Verified Related Work (all 7 DOIs checked against Crossref/OpenAlex/Semantic Scholar/PDFs)
- [x] Clean kernel execution of `notebooks/workbook.ipynb` (0 errors) and export of `submission/workbook.html` (`<!DOCTYPE html>`, 14 embedded PNGs)
- [x] Presentation outline & time budget (`PRESENTATION_GUIDE.md`)

### Requires Group Coordination
- [ ] Sync this audited package with any recent teammate GitHub commits using Section 5 above
- [ ] Assign speaking parts across team members using `PRESENTATION_GUIDE.md` (~20 minutes total, max ~22 minutes)
- [ ] Build accompanying slides in `presentation/` referencing `figures/*.png` and `submission/workbook.html`

### Requires Human Recording & Submission (NOT Completed)
- [ ] Record the ~20-minute presentation video and export as standard `video/mp4` (>1 MB)
- [ ] Upload MP4 to Google Drive ("Anyone with the link") or YouTube and save the single-line URL in `submission/video_url.txt`
- [ ] Run `python scripts/verify_submission.py --verify-remote` and confirm `[PASS]`
- [ ] Upload `submission/workbook.html` and `submission/video_url.txt` to Gradescope by the Week 10 deadline (no late window without OSD accommodation)
- [ ] Complete Week 11 peer grading (`responses.txt`) for the remaining 4/29 marks

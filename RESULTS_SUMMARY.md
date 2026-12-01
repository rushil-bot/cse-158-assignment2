# Verified Results Summary — CSE 158 Assignment 2

All figures below were generated directly from `Airline_review.csv` via `scripts/run_full_experiments.py` and `notebooks/workbook.ipynb` (`models/*.csv`, `models/experiment_summary.json`).

---

## 1. Dataset & Splits
- **Raw CSV:** `23,171` rows (`497` airlines, `13,327` routes, `1,024` aircraft, `2002-01-06` to `2023-07-27`).
- **Deduplicated (`airline` + `full_text` + `review_text`):** `23,046` rows (`33.83%` `recommended=1`; `0` missing `Review Date`; `3,754` missing `Date Flown`; `748` missing `Overall_Rating`).
- **Stratified Split (65/15/20, `seed=42`):** Train `14,979` (`33.83%` pos), Val `3,457` (`33.84%` pos), Test `4,610` (`33.84%` pos).
- **Temporal Split (65/15/20):** Train `14,980` (`2002-01-06..2022-06-29`, `38.77%` pos), Val `3,457` (`2022-06-29..2023-02-15`, `25.77%` pos), Test `4,609` (`2023-02-15..2023-07-27`, `23.84%` pos).

---

## 2. Task 1 Classification Results (Matched `max_features=20,000, min_df=3`)

### Stratified Test Set (`n = 4,610`, `pos = 33.84%`)
| Model | ROC-AUC | PR-AUC | Accuracy | Bal. Acc | Precision | Recall | F1 | Macro-F1 | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid (Meta+TFIDF+Lex)** (`C=4.0`) | **0.9736** | **0.9536** | **0.9297** | **0.9171** | **0.9109** | **0.8782** | **0.8943** | **0.9208** | **0.1902** | **0.0534** | 0.0151 |
| **TF-IDF + LR** (`C=2.0`) | 0.9639 | 0.9328 | 0.9128 | 0.8992 | 0.8819 | 0.8571 | 0.8693 | 0.9019 | 0.2348 | 0.0674 | 0.0394 |
| **Airline-Segment LF** (`k=12, reg=0.05`) | 0.7815 | 0.6534 | 0.7438 | 0.6752 | 0.6779 | 0.4628 | 0.5501 | 0.6855 | 0.5246 | 0.1742 | 0.0334 |
| **Metadata Bias (LR)** (`C=0.5`) | 0.7802 | 0.6506 | 0.7475 | 0.6809 | 0.6823 | 0.4750 | 0.5601 | 0.6915 | 0.5238 | 0.1740 | 0.0206 |
| **Airline Rate** (`smoothing=5.0`) | 0.7374 | 0.5976 | 0.7187 | 0.6418 | 0.6319 | 0.4038 | 0.4928 | 0.6491 | 0.5566 | 0.1876 | 0.0125 |
| **Majority** | 0.5000 | 0.3384 | 0.6616 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.3982 | 0.6400 | 0.2239 | 0.0001 |

### Chronological Temporal Test Set (`n = 4,609`, `pos = 23.84%`)
| Model | ROC-AUC | PR-AUC | Accuracy | Bal. Acc | Precision | Recall | F1 | Macro-F1 | Log Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF + LR** (`C=2.0`) | **0.9712** | **0.9416** | **0.9447** | 0.9105 | **0.9162** | 0.8453 | **0.8793** | **0.9217** | 0.1784 | 0.0470 | 0.0452 |
| **Hybrid (Meta+TFIDF+Lex)** (`C=4.0`) | 0.9709 | 0.9388 | 0.9436 | **0.9130** | 0.9038 | **0.8544** | 0.8784 | 0.9208 | **0.1688** | **0.0456** | **0.0233** |
| **Airline-Segment LF** (`k=8, reg=0.05`) | 0.6373 | 0.4107 | 0.7724 | 0.6003 | 0.5458 | 0.2712 | 0.3623 | 0.6119 | 0.5635 | 0.1882 | 0.1338 |
| **Metadata Bias (LR)** (`C=5.0`) | 0.6160 | 0.3816 | 0.7709 | 0.5911 | 0.5429 | 0.2475 | 0.3400 | 0.6007 | 0.5703 | 0.1904 | 0.1310 |
| **Airline Rate** (`smoothing=5.0`) | 0.6015 | 0.3629 | 0.7761 | 0.5677 | 0.6098 | 0.1692 | 0.2650 | 0.5664 | 0.5675 | 0.1899 | 0.1388 |
| **Majority** | 0.5000 | 0.2384 | 0.7616 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.4323 | 0.5995 | 0.2039 | 0.1492 |

### Secondary Regression (`overall_rating` 1–9, clipped to `[1, 9]`)
- **Stratified (`n=4,464`):** Mean Baseline `RMSE=2.8692, MAE=2.4761, R²=-0.0001` → `TF-IDF + Ridge` (`alpha=5.0`): **`RMSE=2.0904, MAE=1.5438, R²=0.4692`**.
- **Temporal (`n=4,609`):** Mean Baseline `RMSE=2.6883, MAE=2.4601, R²=-0.2051` → `TF-IDF + Ridge` (`alpha=5.0`): **`RMSE=1.8934, MAE=1.3201, R²=0.4022`**.
*(Note: `PR-AUC` above uses `sklearn.metrics.average_precision_score`. In the chronological split, `47` airlines accounting for `2,793` of `4,609` test rows [`60.6%`] never appeared in `train_t`, and `TF-IDF + LR` vs. `Hybrid` ROC-AUC difference `+0.0003` has 95% review-level bootstrap CI `[-0.0013, +0.0018]`. Overall evaluation is exploratory where successive diagnostics were informed by observed test results.)*

---

## 3. Feature Ablation Summary (Stratified Test, `C=4.0`, 1,000-Sample Paired Bootstrap vs. Full Hybrid)
| Variant | Accuracy | Macro-F1 | ROC-AUC | PR-AUC | Δ ROC-AUC (95% CI) | Δ PR-AUC (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **Full Hybrid (Meta+TFIDF+Domain)** | 0.9297 | 0.9208 | 0.9736 | 0.9536 | `0.0000` (baseline) | `0.0000` (baseline) |
| **Without Domain (Meta+TFIDF)** | **0.9308** | **0.9220** | **0.9740** | **0.9548** | `+0.0004 [-0.0003, +0.0010]` | `+0.0012 [-0.0000, +0.0026]` |
| **TF-IDF Only** | 0.9128 | 0.9021 | 0.9636 | 0.9337 | `-0.0100 [-0.0131, -0.0069]` | `-0.0199 [-0.0268, -0.0136]` |
| **Without Metadata (TFIDF+Domain)** | 0.9106 | 0.8996 | 0.9634 | 0.9332 | `-0.0102 [-0.0134, -0.0071]` | `-0.0204 [-0.0271, -0.0145]` |
| **Without TF-IDF (Meta+Domain)** | 0.8030 | 0.7732 | 0.8697 | 0.7739 | `-0.1040 [-0.1142, -0.0951]` | `-0.1797 [-0.1989, -0.1619]` |
| **Domain Only (8 feats)** | 0.7466 | 0.6967 | 0.8103 | 0.6457 | `-0.1633 [-0.1748, -0.1513]` | `-0.3079 [-0.3315, -0.2836]` |
| **Lexicon Only (5 counts)** | 0.7293 | 0.6562 | 0.7996 | 0.6154 | `-0.1740 [-0.1859, -0.1619]` | `-0.3382 [-0.3606, -0.3145]` |
| **Metadata Only** | 0.7486 | 0.7021 | 0.7800 | 0.6556 | `-0.1936 [-0.2079, -0.1803]` | `-0.2980 [-0.3220, -0.2732]` |

*(On the Temporal test set, `Without Domain` reaches `0.9711` ROC-AUC and `TF-IDF Only` reaches `0.9709` ROC-AUC / `0.9417` PR-AUC vs. Full Hybrid `0.9709` / `0.9388`.)*

---

## 4. Calibration, Error Analysis, Subgroups & Masking Robustness
- **Validation-Fitted Calibration (Platt Scaling):**
  - Stratified `Hybrid`: Brier `0.0534 → 0.0529`, ECE `0.0151 → 0.0065`; `TF-IDF + LR`: Brier `0.0674 → 0.0655`, ECE `0.0394 → 0.0090`.
  - Temporal `TF-IDF + LR`: Brier `0.0470 → 0.0435`, ECE `0.0452 → 0.0064`; `Hybrid`: Brier `0.0456 → 0.0447`, ECE `0.0233 → 0.0092`.
- **Error Analysis (`Hybrid` Stratified, `n=4,610`):** `TN=2,916` (mean conf `0.9435`), `TP=1,370` (`0.9050`), `FP=134` (`0.7285`, `75.4%` contain mixed-sentiment contrast cues), `FN=190` (`0.7465`, `45.3%` mention delays/cancellations). High-confidence errors also expose possible label inconsistency or noise (e.g., `overall_rating=9.0` with `recommended=0`).
- **Subgroups (`Hybrid` Stratified):** Strong across `Economy Class` (ROC-AUC `0.9760`, Macro-F1 `0.9244`), `Business Class` (`0.9468`, `0.8776`), `Long-Tail airlines <10 train` (`0.9842`, `0.9127` vs. `Airline Rate` `0.6555`), and all `traveller_type` groups (`0.9668–0.9800`). `Unknown` cabin (`n=193`, `4.1%` pos) exhibits an accuracy paradox: `96.4%` accuracy vs. `0.6018` Macro-F1 and `0.1250` recall.
- **Recommendation-Language Masking (`13.77%` train / `12.45%`=`574` test modified; `90` test rows still retain non-template `\brecommend`):**
  - `TF-IDF + LR` on full test: `0.9639` (`Orig->Orig`) → `0.9638` (`Orig->Masked`) → `0.9638` (`Masked->Masked`).
  - Inside the `574`-review affected subset: `0.9872` → `0.9859` → `0.9860` ROC-AUC (Macro-F1 `0.9214 → 0.9184 → 0.9184`).
  - `Hybrid` inside affected subset: `0.9900` → `0.9884` → `0.9886` ROC-AUC.
- **Task 2 Service Associations (with Missingness Indicators, Observational/Non-Causal):** `value_for_money` has the strongest association across all segments (log-odds `+2.05` to `+2.73`, bivariate $r=0.82\text{–}0.88$), followed by `ground_service` (`+1.19` in Economy, $r=0.81$) and `cabin_service` (`+0.89` in Business, `+1.41` in First Class, $r=0.70\text{–}0.76$).

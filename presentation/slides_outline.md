# Slide outline

26 slides in 16:9, one narration clip each. Pale sky-blue background, navy title band, Calibri (Consolas for code only), white table and code panels, red for annotations, yellow highlighter rows. A small plane on a dashed line at the bottom right moves along as the deck goes on. The workbook uses zero-based cell indices.

| Slide / clip | Rubric section | Title |
|---|---|---|
| 01 | Opening | What goes with an airline recommendation? |
| 02 | 1. Predictive task | Can we predict the verdict from the review? |
| 03 | 1. Predictive task | Keep training, tuning and testing separate |
| 04 | 2. Data and exploration | Where the reviews came from |
| 05 | 2. Data and exploration | The missing 10s look like stored 1s |
| 06 | 2. Data and exploration | Blank fields tell us something about the era |
| 07 | 2. Data and exploration | Recommendation rates vary across groups |
| 08 | 2. Data and exploration | The later test is also a cold-start test |
| 09 | 3. Modeling | Start with course baselines |
| 10 | 3. Modeling | Let airline and segment interact |
| 11 | 3. Modeling | Build the text-only and hybrid models |
| 12 | 3. Modeling | Validation says to keep the stopwords |
| 13 | 4. Evaluation | Text leads on the stratified test |
| 14 | 4. Evaluation | Text holds up on the temporal test |
| 15 | 4. Evaluation | A high accuracy can hide weak ranking |
| 16 | 4. Evaluation | Is the hybrid better than text alone? |
| 17 | 4. Evaluation | Where did the random-split gain come from? |
| 18 | 4. Evaluation | Text predicts overall scores on both targets |
| 19 | 4. Evaluation | Where do the scores hold up? |
| 20 | 4. Evaluation | Word weights show why negation matters |
| 21 | 4. Evaluation | Value for money has the largest association |
| 22 | 4. Evaluation | Ground service differs across cabins |
| 23 | 4. Evaluation | A good flight can still get a “no” |
| 24 | 4. Evaluation | Read the confident mistakes |
| 25 | 5. Related work | How do other airline studies compare? |
| 26 | 5. Related work | What carries over from related work? |

## Slide 1: What goes with an airline recommendation?

**Workbook**  Cell 0 (Markdown)

**Clip 01**  Open on the title slide. No cutaway needed.

CSE 158 / 258, Assignment 2

23,044 airline reviews, 497 airlines, 2002 to 2023 (airlinequality.com, via Kaggle)  
**Task 1:** predict the yes/no recommendation from the review and flight details  
**Task 2:** which service ratings go with the verdict and the overall score?

## Slide 2: Can we predict the verdict from the review?

**Workbook**  Cell 2 (Markdown), Cell 3, In [2]

**Clip 02**  Slide first (the function is on it), then the notebook cell with the blocked attempts.

Task 1: predict yes / no

- Allowed context: airline, cabin, traveller type, route, aircraft, verified
- Allowed text: title + body (leading verification tags stripped)
- Date only orders the temporal split

Task 2: describe associations

- All seven service sub-ratings are model inputs here
- L2 logistic (verdict) and Ridge (overall score), standardized
- Compare cabins and trip types

```python
def task1_inputs(df, feature_cols):
    cols = list(feature_cols)
    assert_no_task1_leakage(cols)            # raises if a rating is in the list
    return select_task1_dataframe(df)[cols]  # drops every forbidden column
```

abbreviated excerpt

> Task 1 never sees the verdict, the overall score, the seven sub-ratings, or anything built from them.

Footer: workbook cell 3, In [2], abbreviated excerpt (docstring and type annotations cut, comments added)

## Slide 3: Keep training, tuning and testing separate

**Workbook**  Cell 4 (Markdown), Cell 13, In [6]

**Clip 03**  Stay on the split table, then show the assertions.

| Split (65/15/20) | Train | Validation | Test | Yes rate (train / val / test) |
| --- | --- | --- | --- | --- |
| Stratified | 14,978 | 3,457 | 4,609 | 33.8% / 33.8% / 33.8% |
| Temporal | 14,978 | 3,457 | 4,609 | 38.8% / 25.8% / 23.8% |

- Duplicates are removed before splitting: same airline + full text, then same normalized body
- No review appears in two splits (the notebook asserts this)
- Vocabulary, IDF, encoders and scalers are fit on train only. Validation picks settings.
- Temporal test runs 2023-02-15 to 2023-07-27

## Slide 4: Where the reviews came from

**Workbook**  Cell 5 (Markdown), Cell 6, In [3], Cell 7 (Markdown)

**Clip 04**  Slide, then the summary table in the notebook.

23,171 raw rows, 23,044 after removing 127 duplicates

- Kaggle “Airline Reviews” file, scraped from airlinequality.com
- People chose to write these, and the file keeps at most 100 per airline
- 33.8% recommend
- Cleaning: parse ordinal dates (“1st”, “22nd”), ratings to numbers, blank categories to “Unknown”
- We strip the leading verification tags (“Trip Verified |”, “Not Verified |”)

## Slide 5: The missing 10s look like stored 1s

**Workbook**  Cell 9, In [4], Cell 10 (Markdown), Cell 11, In [5]

**Clip 05**  Compare the two groups stored as 1, then the repair.

| Mean sub-rating (1 to 5) | stored 1, “no” | stored 1, “yes” | stored 9, “yes” |
| --- | --- | --- | --- |
| Reviews | 9,319 | 2,264 | 1,758 |
| Cabin staff | 1.68 | 4.86 | 4.67 |
| Value for money | 1.18 | 4.68 | 4.46 |

- Share of “yes”: 1.4% for a stored 2, 19.6% for a stored 1, 99.5% for a stored 9
- 2,046 of the “1 + yes” rows are checkable, meaning at least three filled-in sub-ratings. 93.7% of those average 4 or more (0.7% average 2 or less).
- Repair: set all 2,264 “1 + yes” rows to 10. Mean rating goes from 3.14 to 4.06.
- The rule reads the verdict, so the repaired column stays out of Task 1. We keep both versions.

## Slide 6: Blank fields tell us something about the era

**Workbook**  Cell 15, In [7], Cell 16, In [8], Cell 21, In [10]

**Clip 06**  Chart first, then the early-review example.

**Figure** [figures/eda_missingness_and_ratings.png](../figures/eda_missingness_and_ratings.png), Cell 16, In [8]

Ground service is blank in 82.4% of 2002–2015 reviews and 8.0% of 2020–2023 reviews.  
Task 2 fills blanks with the median and adds a missing flag. A score of 0 counts as blank.

## Slide 7: Recommendation rates vary across groups

**Workbook**  Cell 16, In [8], Cell 17 (Markdown)

**Clip 07**  Cabin panel and the red circle, then two cutaways.

**Figure** [figures/eda_segments_verified.png](../figures/eda_segments_verified.png), Cell 16, In [8]

Annotation (red): no cabin filled in

Business 54.4%, First 58.1%, Economy 32.9%. The 988 blank-cabin reviews: 3.2%.  
Median length is 118 words for “no” and 86 for “yes”.

## Slide 8: The later test is also a cold-start test

**Workbook**  Cell 13, In [6], Cell 19, In [9], Cell 20 (Markdown)

**Clip 08**  Table, then the capped-airline examples.

| Temporal test subset | Reviews | Airlines | Yes rate |
| --- | --- | --- | --- |
| Airline seen in training | 1,816 | 180 | 30.9% |
| Airline not in training | 2,793 | 47 | 19.3% |

60.6%

of the later test reviews are from airlines with no training reviews at all

- 151 airlines sit at the 100-review cap. All of Lufthansa’s reviews are from 2023.
- So the time period and the airline mix both change

## Slide 9: Start with course baselines

**Workbook**  Cell 4 (Markdown), Cell 24 (Markdown), Cell 26, In [11], Cell 29 (Markdown), Cell 35, In [16]

**Clip 09**  Table, then the smoothing code.

| Model | What it does | What it misses |
| --- | --- | --- |
| Majority | p = training yes rate | can’t rank reviews |
| Smoothed airline rate | (yes + k × global rate) / (n + k), per airline | new airline gets the global rate |
| Metadata bias | sigmoid(intercept + context biases) | additive only |
| Airline × segment LF | biases + dot product of learned vectors | needs data for each group |
| TF-IDF + logistic | review words and adjacent pairs | limited word order |
| Hybrid (ours) | logistic on text + context + lexicon | one penalty for all blocks |

The three logistic regressions minimize  C × summed log loss + ½ ‖w‖²

## Slide 10: Let airline and segment interact

**Workbook**  Cell 24 (Markdown), Cell 28, In [12], Cell 29 (Markdown), Cell 33, In [15]

**Clip 10**  The update lines are on the slide. Cut to the notebook for the whole loop.

p(airline a, segment s) = sigmoid(α + bₐ + bₛ + γₐ · γₛ)        segment = cabin × traveller type

```python
err = pred - y[idx]  # d(logloss)/d(score)
self.alpha   -= self.lr * err
self.b_a[ai] -= self.lr * (err + self.reg * self.b_a[ai])
self.b_s[si] -= self.lr * (err + self.reg * self.b_s[si])
p_old = self.P[ai].copy()
self.P[ai]   -= self.lr * (err * self.Q[si] + self.reg * self.P[ai])
self.Q[si]   -= self.lr * (err * p_old      + self.reg * self.Q[si])
```

- Minimize Σ [log loss + (μ/2)(bₐ² + bₛ² + ‖γₐ‖² + ‖γₛ‖²)], penalty applied once per review
- Unseen airline: intercept + segment bias
- Non-convex. Cost grows with epochs × reviews × factors.
- Validation log loss without / with factors: 0.533 / 0.529 (stratified), 0.542 / 0.524 (temporal)

Footer: workbook cell 28, In [12] (spacing lined up)

## Slide 11: Build the text-only and hybrid models

**Workbook**  Cell 24 (Markdown), Cell 26, In [11], Cell 29 (Markdown), Cell 48 (Markdown)

**Clip 11**  Slide, then the full feature builder.

TF-IDF + logistic

- Unigrams + bigrams, up to 50,000 terms
- Log counts × smoothed train IDF, L2 normalized
- Readable weights, word order stops at bigrams

Hybrid

- [ one-hot context | TF-IDF | lexicon ], stacked sparse
- Lexicon: length, exclamations, 5 word lists, standardized
- Same logistic loss, one penalty for everything

```python
cat = X_df[self.cat_cols]
blocks.append(self.encoder.fit_transform(cat) if fit else self.encoder.transform(cat))
blocks.append(self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts))
dom = extract_domain_features(X_df, self.text_col)
dom = self.scaler.fit_transform(dom) if fit else self.scaler.transform(dom)
blocks.append(csr_matrix(dom))
return hstack(blocks).tocsr()
```

abbreviated excerpt

Overall score: Ridge, minimize Σ(r − wᵀx − b)² + α‖w‖². Tuned on validation RMSE, clipped to 1–10.

Footer: workbook cell 26, In [11], abbreviated excerpt of _build_features (X_df/texts/blocks setup and use_* checks cut)

## Slide 12: Validation says to keep the stopwords

**Workbook**  Cell 29 (Markdown), Cell 31, In [13], Cell 32, In [14], Cell 33, In [15], Cell 37, In [17]

**Clip 12**  Stopword example on the slide, then the notebook.

| Validation log loss | Strat., removed | Strat., kept | Temp., removed | Temp., kept |
| --- | --- | --- | --- | --- |
| TF-IDF + LR | 0.215 | 0.205 | 0.159 | 0.145 |
| Hybrid | 0.186 | 0.172 | 0.158 | 0.141 |

“I would **not** recommend”  and  “I would recommend”   both become   `recommend`

- sklearn’s list drops: not, no, never, nor, cannot, none, nothing, would
- Text models pick C = 16. Latent factors pick K = 4 (stratified) and 8 (temporal).
- Metadata model keeps route and aircraft. Hybrid is better without them.
- Leakage audit: shuffle or delete all ratings and the label, predictions change by exactly 0

## Slide 13: Text leads on the stratified test

**Workbook**  Cell 39, In [18]

**Clip 13**  Stay on the slide. Go up the table from Majority. Hybrid row is highlighted.

4,609 test reviews, 33.8% recommend

| Model | ROC AUC | PR AUC | Log loss | Macro-F1 @ val cutoff |
| --- | --- | --- | --- | --- |
| Hybrid | 0.976 | 0.961 | 0.180 | 0.926 |
| TF-IDF + LR | 0.965 | 0.938 | 0.224 | 0.904 |
| Metadata bias | 0.839 | 0.720 | 0.464 | 0.763 |
| Airline × segment LF | 0.780 | 0.649 | 0.524 | 0.707 |
| Airline rate | 0.737 | 0.598 | 0.558 | 0.664 |
| Majority | 0.500 | 0.338 | 0.640 | 0.398 |

Cutoff picked on validation (hybrid: 0.50). Accuracy, Brier and ECE are in the workbook.

## Slide 14: Text holds up on the temporal test

**Workbook**  Cell 39, In [18], Cell 41 (Markdown)

**Clip 14**  Same layout as slide 13. Then the line under the table.

4,609 test reviews, 23.8% recommend

| Model | ROC AUC | PR AUC | Log loss | Macro-F1 @ val cutoff |
| --- | --- | --- | --- | --- |
| Hybrid | 0.976 | 0.950 | 0.148 | 0.934 |
| TF-IDF + LR | 0.974 | 0.950 | 0.150 | 0.931 |
| Metadata bias | 0.764 | 0.551 | 0.466 | 0.705 |
| Airline × segment LF | 0.642 | 0.407 | 0.533 | 0.630 |
| Airline rate | 0.601 | 0.363 | 0.568 | 0.610 |
| Majority | 0.500 | 0.238 | 0.599 | 0.432 |

Airline rate: 77.6% accuracy, but always saying “no” gets 76.2%. Its macro-F1 is 0.566 at a 0.50 cutoff and 0.610 at the validation cutoff.

## Slide 15: A high accuracy can hide weak ranking

**Workbook**  Cell 38 (Markdown), Cell 39, In [18], Cell 40, In [19], Cell 41 (Markdown)

**Clip 15**  ROC and PR plots while the metrics are explained, then the calibration slide.

**Figure** [figures/eval_calibration_curves.png](../figures/eval_calibration_curves.png), Cell 40, In [19]

ROC AUC ranks, PR AUC looks at the “yes” side, log loss punishes confident misses. ECE on the later test: majority 0.149, airline rate 0.139, text models 0.011 and 0.014.

## Slide 16: Is the hybrid better than text alone?

**Workbook**  Cell 42, In [20], Cell 43 (Markdown)

**Clip 16**  Bootstrap code first, then the slide table.

Hybrid minus the other model, × 100, with 95% paired bootstrap interval

|  | Stratified | Temporal |
| --- | --- | --- |
| vs text, ROC AUC | +1.12  [0.80, 1.44] | +0.16  [−0.02, 0.34] |
| vs text, PR AUC | +2.31  [1.65, 2.93] | +0.06  [−0.22, 0.32] |
| vs text, log loss | −4.39  [−5.60, −3.24] | −0.29  [−0.71, 0.15] |
| vs text, macro-F1 | +1.99  [1.31, 2.74] | +0.53  [−0.03, 1.04] |
| vs metadata, ROC AUC | +13.72  [12.54, 14.74] | +21.20  [19.47, 22.91] |

Macro-F1 uses the 0.50 cutoff. (Slides 13 and 14 use validation cutoffs.)

> On the later test, all four intervals against plain text include zero. The gap to metadata doesn’t go away on either split.

## Slide 17: Where did the random-split gain come from?

**Workbook**  Cell 44, In [21], Cell 45 (Markdown), Cell 46, In [22], Cell 47 (Markdown)

**Clip 17**  Ablation table, then the blank-cabin cell.

| Test log loss | Stratified | Temporal |
| --- | --- | --- |
| Text only (hybrid’s settings) | 0.224 | 0.151 |
| Text + lexicon | 0.225 | 0.151 |
| Text + metadata | 0.178 | 0.147 |
| Full hybrid | 0.180 | 0.148 |

- Adding the lexicon to text: +0.0011 (stratified) and +0.0007 (temporal), so slightly worse
- **196 blank-cabin reviews (4.3% of the stratified test) are 79% of the hybrid’s log-loss gain over tuned TF-IDF**
- On those rows, text alone scores 0.979 and the hybrid 0.160. 153 of them are from 2008 or earlier.
- Where cabin is filled in: −0.010 [−0.017, −0.002]. The temporal test has no blank cabins.

## Slide 18: Text predicts overall scores on both targets

**Workbook**  Cell 48 (Markdown), Cell 49, In [23], Cell 50 (Markdown)

**Clip 18**  Chart, then the stored-target columns.

**Figure** [figures/eval_rating_regression.png](../figures/eval_rating_regression.png), Cell 49, In [23]

| RMSE (R²) | Repaired, strat. | Repaired, temp. | Stored, strat. | Stored, temp. |
| --- | --- | --- | --- | --- |
| Global mean | 3.42 (0.00) | 3.46 (−0.14) | 2.89 (0.00) | 2.69 (−0.21) |
| Airline mean | 3.03 (0.21) | 3.31 (−0.05) | 2.68 (0.14) | 2.62 (−0.15) |
| Metadata Ridge | 2.96 (0.25) | 3.23 (0.00) | 2.63 (0.17) | 2.54 (−0.07) |
| TF-IDF Ridge | 1.61 (0.78) | 1.52 (0.78) | 2.09 (0.48) | 1.88 (0.41) |

Test n = 4,458 / 4,609. The repair uses the verdict, so part of the repaired-target gain is built in.

## Slide 19: Where do the scores hold up?

**Workbook**  Cell 52, In [24], Cell 54, In [25], Cell 55, In [26], Cell 58, In [27], Cell 61, In [28], Cell 64, In [29]

**Clip 19**  Chart with the red circle, on screen before the first line, then one notebook cell per check, in this order.

**Figure** [figures/eval_volume_tiers.png](../figures/eval_volume_tiers.png), Cell 55, In [26]

Annotation (red): Airline-rate ROC AUC = 0.500

Unseen airlines, temporal ROC AUC: airline rate 0.500, metadata 0.744, TF-IDF 0.966, hybrid 0.969  
Business Class vs Economy (hybrid ROC AUC): 0.962 vs 0.978 stratified, 0.962 vs 0.975 temporal  
Cheating reference, 7 sub-ratings only: 0.983 / 0.986

## Slide 20: Word weights show why negation matters

**Workbook**  Cell 33, In [15], Cell 67, In [30], Cell 68 (Markdown)

**Clip 20**  Stay on the bars, then the notebook for "reviews" and the cabin weight.

**Figure** [figures/eval_top_ngrams.png](../figures/eval_top_ngrams.png), Cell 67, In [30]

“not” −11.7, “never” −8.9, but “not bad” +4.9. These are fitted weights inside one model.

## Slide 21: Value for money has the largest association

**Workbook**  Cell 70, In [31], Cell 72, In [32], Cell 73 (Markdown), Cell 80, In [37]

**Clip 21**  Heat map and coefficient table, then stored vs repaired.

**Figure** [figures/task2_subrating_correlation.png](../figures/task2_subrating_correlation.png), Cell 70, In [31]

Coefficient per standard deviation

| Sub-rating | Log-odds | Rating points |
| --- | --- | --- |
| Value for money | +2.39 | +1.98 |
| Ground service | +1.07 | +0.69 |
| Cabin staff | +0.81 | +0.31 |

- n = 23,044 (verdict), 22,296 (repaired rating)
- Correlations run from 0.62 to 0.81
- Stored rating: food −0.15, seat −0.11. Repaired: +0.25, +0.21
- Associations from one form, not effects

## Slide 22: Ground service differs across cabins

**Workbook**  Cell 76, In [34], Cell 78, In [36], Cell 79 (Markdown)

**Clip 22**  Left panel with the red circle, on screen before the first line, then the contrasts.

**Figure** [figures/task2_drivers_cabin_type.png](../figures/task2_drivers_cabin_type.png), Cell 76, In [34]

Annotation (red): Economy is right of Business

Ground service, Business − Economy: verdict −0.455 [−0.730, −0.118], rating −0.214 [−0.324, −0.110]  
Business − leisure trips (pooled): rating −0.232 [−0.357, −0.109]

## Slide 23: A good flight can still get a “no”

**Workbook**  Cell 83, In [38], Cell 84, In [39], Cell 85 (Markdown)

**Clip 23**  Counts, then hold on the quote box while the review is read.

| Mean of at least 3 sub-ratings | Disagrees with the verdict | Share |
| --- | --- | --- |
| High (4 or more) | 68 of 4,455 say “no” | 1.5% |
| Low (2 or less) | 62 of 9,045 say “yes” | 0.7% |

Air Canada rouge, average sub-rating 4.0, recommended: no

> “I’m clearly owed a refund” Ground and flight crews were excellent. Flight was efficient and comfortable. But I’ll never fly Air Canada (Rouge or otherwise) again. This was originally a BOS-YYT itinerary via YUL. 11 hrs before [...] but have no idea how much or whether I’ll see it in days or months. Nobody takes responsibility. It’s a shame, because the flight experience itself was lovely. But this airline is a mess.

High scores but “no”: 51.5% mention delays/cancellations and 14.7% fees/refunds (26.9% and 5.4% for high scores with “yes”)

Footer: workbook cells 83 and 84, In [38] and In [39]

## Slide 24: Read the confident mistakes

**Workbook**  Cell 87, In [40], Cell 88, In [41], Cell 89 (Markdown)

**Clip 24**  Hold on the two quote boxes while they are read.

Dniproavia, 2011 (stratified test)  
p(yes) = 0.996, recorded: **no**

> “Airport check-in was fast and polite. Plane was pretty old Embraer with tight legroom. Catering consisted of tea coffee water all looked and smelled uninspiring. The crew was young and nice. Ticket price was a good deal. Flight was on time. Ok for 50 min flight.”

ITA Airways, 2023 (temporal test)  
p(yes) = 0.001, recorded: **yes**

> “do not fly with them if you can avoid it” Simply the worst customer experience. [...] Either way, do not fly with them if you can avoid it. Any of the low cost airlines that operate inside Italy far exceed the experience with ITA.

- Stratified hybrid at 0.50: 133 false positives, 171 false negatives out of 4,609
- Repaired scores of 5–7: 556 of 4,458 rated test reviews, 133 of the 304 errors (43.8%)
- We kept the recommendation labels as recorded

Footer: workbook cells 87 and 88, In [40] and In [41]

## Slide 25: How do other airline studies compare?

**Workbook**  Cell 93 (Markdown), Cell 94 (Markdown), Cell 95 (Markdown)

**Clip 25**  Slide, then the full table.

| Study | Data and task | Reported |
| --- | --- | --- |
| Lucini et al. (2020) | 55k+ airline reviews, 27 LDA topics, recommendation | 79.95% accuracy (direction only) |
| Roumeliotis et al. (2025) | 6,000 rows of this same CSV, star rating from text | ~29–33% accuracy (other target) |
| Sezgen et al. (2019) | 5,000+ TripAdvisor reviews, LSA | satisfaction themes |
| Brochado et al. (2019) | 1,200 TripAdvisor reviews, Leximancer | themes linked to value scores |
| Ours | 23,044 reviews, yes/no from text + context | 93.4% / 95.3% accuracy (hybrid) |

Different data, period and protocol, so this isn’t a like-for-like win.  
Value for money and staff show up across studies. Ground service is second for us.

## Slide 26: What carries over from related work?

**Workbook**  Cell 93 (Markdown), Cell 94 (Markdown), Cell 95 (Markdown)

**Clip 26**  Stay on the slide. Optional scroll of the limitations.

- **McAuley et al. 2012:** aspect ratings move together. Ours correlate 0.62 to 0.81.
- **Wang et al. 2010 (LARA):** infer aspect scores from review text and the overall rating. Could fill our blank fields.
- **Koren et al. 2009:** biases + factors. For us the biases do nearly all of it.
- **HFT 2013:** text + ratings, but predicts unseen user–item ratings. We read the review we score.

Limits

- Volunteered, capped reviews. Some labels look wrong. The 10s are our inference.
- Task 2 is associations from one form, not effects

> The review text carries most of the verdict signal on both splits.

Related-work citations are in Cell 95 of the workbook and in the speaker notes for slides 25 and 26.

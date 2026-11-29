# Recording shot list

One clip per slide. Timeline is **21:04**, built from the measured lengths of the generated clips in `presentation/audio/laptop_mic/` plus a 1 second gap between clips.

Open [the slides](slides.pptx) and [the executed workbook](../submission/workbook.html). Cell indices are zero-based. Markdown cells have no input prompt. When a clip lists several screens, start on the slide and follow the cues in order.

Annotations already drawn on slides: slide 7, red circle + arrow on the no-cabin bar; slide 19, red circle + arrow on the airline-rate point at unseen (0); slide 22, red circle + arrow on ground service; slide 23, real review in a plain box; slide 24, two real reviews in plain boxes. Boxed takeaways are only on slides 2, 16, 26.

| Clip | Time | Words | Slide | Evidence | On-slide annotation |
|---|---|---|---|---|---|
| 01 | 00:00–00:27 | 86 | 1 | Cell 0 (Markdown) |  |
| 02 | 00:28–01:14 | 127 | 2 | Cell 2 (Markdown), Cell 3, In [2] |  |
| 03 | 01:15–02:02 | 131 | 3 | Cell 4 (Markdown), Cell 13, In [6] |  |
| 04 | 02:03–02:42 | 107 | 4 | Cell 5 (Markdown), Cell 6, In [3], Cell 7 (Markdown) |  |
| 05 | 02:43–03:36 | 160 | 5 | Cell 9, In [4], Cell 10 (Markdown), Cell 11, In [5] |  |
| 06 | 03:37–04:22 | 130 | 6 | Cell 15, In [7], Cell 16, In [8], Cell 21, In [10] |  |
| 07 | 04:23–05:01 | 106 | 7 | Cell 16, In [8], Cell 17 (Markdown) | red circle + arrow on the no-cabin bar |
| 08 | 05:02–05:37 | 97 | 8 | Cell 13, In [6], Cell 19, In [9], Cell 20 (Markdown) |  |
| 09 | 05:38–06:22 | 124 | 9 | Cell 4 (Markdown), Cell 24 (Markdown), Cell 26, In [11], Cell 29 (Markdown), Cell 35, In [16] |  |
| 10 | 06:23–07:10 | 136 | 10 | Cell 24 (Markdown), Cell 28, In [12], Cell 29 (Markdown), Cell 33, In [15] |  |
| 11 | 07:11–08:01 | 141 | 11 | Cell 24 (Markdown), Cell 26, In [11], Cell 29 (Markdown), Cell 48 (Markdown) |  |
| 12 | 08:02–08:58 | 153 | 12 | Cell 29 (Markdown), Cell 31, In [13], Cell 32, In [14], Cell 33, In [15], Cell 37, In [17] |  |
| 13 | 08:59–09:38 | 116 | 13 | Cell 39, In [18] |  |
| 14 | 09:39–10:25 | 130 | 14 | Cell 39, In [18], Cell 41 (Markdown) |  |
| 15 | 10:26–11:15 | 134 | 15 | Cell 38 (Markdown), Cell 39, In [18], Cell 40, In [19], Cell 41 (Markdown) |  |
| 16 | 11:16–12:06 | 151 | 16 | Cell 42, In [20], Cell 43 (Markdown) |  |
| 17 | 12:07–13:00 | 170 | 17 | Cell 44, In [21], Cell 45 (Markdown), Cell 46, In [22], Cell 47 (Markdown) |  |
| 18 | 13:01–13:45 | 129 | 18 | Cell 48 (Markdown), Cell 49, In [23], Cell 50 (Markdown) |  |
| 19 | 13:46–14:42 | 167 | 19 | Cell 52, In [24], Cell 54, In [25], Cell 55, In [26], Cell 58, In [27], Cell 61, In [28], Cell 64, In [29] | red circle + arrow on the airline-rate point at unseen (0) |
| 20 | 14:43–15:19 | 98 | 20 | Cell 33, In [15], Cell 67, In [30], Cell 68 (Markdown) |  |
| 21 | 15:20–16:17 | 158 | 21 | Cell 70, In [31], Cell 72, In [32], Cell 73 (Markdown), Cell 80, In [37] |  |
| 22 | 16:18–17:02 | 128 | 22 | Cell 76, In [34], Cell 78, In [36], Cell 79 (Markdown) | red circle + arrow on ground service |
| 23 | 17:03–17:59 | 151 | 23 | Cell 83, In [38], Cell 84, In [39], Cell 85 (Markdown) | real review in a plain box |
| 24 | 18:00–19:08 | 179 | 24 | Cell 87, In [40], Cell 88, In [41], Cell 89 (Markdown) | two real reviews in plain boxes |
| 25 | 19:09–20:02 | 145 | 25 | Cell 93 (Markdown), Cell 94 (Markdown), Cell 95 (Markdown) |  |
| 26 | 20:03–21:04 | 176 | 26 | Cell 93 (Markdown), Cell 94 (Markdown), Cell 95 (Markdown) |  |

## Clip 01 · 00:00–00:27

**Slide 1: What goes with an airline recommendation?**

Open on the title slide. No cutaway needed.

## Clip 02 · 00:28–01:14

**Slide 2: Can we predict the verdict from the review?**

Slide first (the function is on it), then the notebook cell with the blocked attempts.

- **Cell 3, In [2]**: the printed forbidden fields and the three "Blocked" lines, then the full `task1_inputs` (the slide is an abbreviated excerpt).

## Clip 03 · 01:15–02:02

**Slide 3: Keep training, tuning and testing separate**

Stay on the split table, then show the assertions.

- **Cell 13, In [6]**: counts, date boundaries and zero-overlap columns.

## Clip 04 · 02:03–02:42

**Slide 4: Where the reviews came from**

Slide, then the summary table in the notebook.

- **Cell 6, In [3]**: raw and deduplicated row counts.

## Clip 05 · 02:43–03:36

**Slide 5: The missing 10s look like stored 1s**

Compare the two groups stored as 1, then the repair.

- **Cell 9, In [4]**: cross-tab with no 10 column, `share_yes` row, sub-rating means.
- **Cell 11, In [5]**: the repair function and the before/after counts.

## Clip 06 · 03:37–04:22

**Slide 6: Blank fields tell us something about the era**

Chart first, then the early-review example.

- `figures/eda_missingness_and_ratings.png` (on the slide): ground service bars on the left, striped bar on the right.
- **Cell 21, In [10]**: the 2002–2008 row and the Azerbaijan Airlines excerpt.

## Clip 07 · 04:23–05:01

**Slide 7: Recommendation rates vary across groups**

Cabin panel and the red circle, then two cutaways.

Annotation: red circle + arrow on the no-cabin bar.

- `figures/eda_segments_verified.png` (on the slide): cabin panel. Red circle and arrow mark the Unknown (no cabin) bar.
- `figures/eda_airlines_top_bottom.png`, Cell 16, In [8]: China Southern down to Viva Air, among the 253 airlines with at least 30 reviews.
- `figures/eda_temporal_drift_and_length.png`, Cell 16, In [8]: year trend, then the length histogram.

## Clip 08 · 05:02–05:37

**Slide 8: The later test is also a cold-start test**

Table, then the capped-airline examples.

- **Cell 19, In [9]**: Lufthansa, British Airways and Delta dates, then seen/unseen rows.

## Clip 09 · 05:38–06:22

**Slide 9: Start with course baselines**

Table, then the smoothing code.

- **Cell 26, In [11]**: `AirlineRateBaseline.fit`, the smoothed numerator and denominator.

## Clip 10 · 06:23–07:10

**Slide 10: Let airline and segment interact**

The update lines are on the slide. Cut to the notebook for the whole loop.

- **Cell 28, In [12]**: error, updates, `p_old`.
- **Cell 33, In [15]**: validation log loss with and without factors.

## Clip 11 · 07:11–08:01

**Slide 11: Build the text-only and hybrid models**

Slide, then the full feature builder.

- **Cell 26, In [11]**: `HybridRecommendationClassifier._build_features`, the `fit` branches and the setup lines left out of the abbreviated excerpt on the slide.

## Clip 12 · 08:02–08:58

**Slide 12: Validation says to keep the stopwords**

Stopword example on the slide, then the notebook.

- **Cell 31, In [13]**: `tune_on_validation`, which takes no test frame.
- **Cell 33, In [15]**: removed words and the two "recommend" sentences.
- `figures/model_validation_tuning.png`, Cell 33, In [15]: response curves.
- **Cell 29**: the solver tolerance note.
- **Cell 37, In [17]**: the two max-change columns, all 0.0.

## Clip 13 · 08:59–09:38

**Slide 13: Text leads on the stratified test**

Stay on the slide. Go up the table from Majority. Hybrid row is highlighted.

- **Cell 39, In [18]**: flash the full stratified table at the end (all metrics, cutoff columns). `figures/eval_model_comparison.png` is an optional cutaway.

## Clip 14 · 09:39–10:25

**Slide 14: Text holds up on the temporal test**

Same layout as slide 13. Then the line under the table.

- **Cell 39, In [18]**: temporal table, accuracy column for Airline Rate and Majority.

## Clip 15 · 10:26–11:15

**Slide 15: A high accuracy can hide weak ranking**

ROC and PR plots while the metrics are explained, then the calibration slide.

- `figures/eval_roc_curves.png`, Cell 40, In [19].
- `figures/eval_pr_curves.png`, Cell 40, In [19].
- `figures/eval_calibration_curves.png` (on the slide): pink and green lines on the right. The majority ECE is in the text line and Cell 39.

## Clip 16 · 11:16–12:06

**Slide 16: Is the hybrid better than text alone?**

Bootstrap code first, then the slide table.

- **Cell 42, In [20]**: `paired_bootstrap_difference`. The slide shows the same differences × 100. Macro-F1 here uses the 0.50 cutoff.

## Clip 17 · 12:07–13:00

**Slide 17: Where did the random-split gain come from?**

Ablation table, then the blank-cabin cell.

- **Cell 44, In [21]**: test log loss for the four variants at 4 decimals.
- **Cell 46, In [22]**: 4.3% / 79% line, 153 of 196, filled-cabin intervals.

## Clip 18 · 13:01–13:45

**Slide 18: Text predicts overall scores on both targets**

Chart, then the stored-target columns.

- `figures/eval_rating_regression.png` (on the slide).
- **Cell 49, In [23]**: all four regression tables with MAE.

## Clip 19 · 13:46–14:42

**Slide 19: Where do the scores hold up?**

Chart with the red circle, on screen before the first line, then one notebook cell per check, in this order.

Annotation: red circle + arrow on the airline-rate point at unseen (0).

- `figures/eval_volume_tiers.png` (on the slide): must be on screen at the line “Circled on the right”. Red circle and arrow mark the airline-rate point at unseen (0).
- **Cell 54, In [25]**: Business and Economy rows on both splits.
- **Cell 52, In [24]**: the leaky reference.
- **Cell 58, In [27]**: words beginning with “recommend” removed.
- **Cell 61, In [28]**: refit without early rows.
- **Cell 64, In [29]**: route/aircraft filled-in flags.

## Clip 20 · 14:43–15:19

**Slide 20: Word weights show why negation matters**

Stay on the bars, then the notebook for "reviews" and the cabin weight.

- `figures/eval_top_ngrams.png` (on the slide).
- **Cell 67, In [30]**: negation weights, the "reviews" examples, `cabin_type_Unknown`. `figures/eval_lexicon_weights.png` is an optional cutaway.

## Clip 21 · 15:20–16:17

**Slide 21: Value for money has the largest association**

Heat map and coefficient table, then stored vs repaired.

- `figures/task2_subrating_correlation.png` (on the slide).
- **Cell 72, In [32]**: pooled coefficients with intervals.
- **Cell 80, In [37]**: stored vs repaired signs.

## Clip 22 · 16:18–17:02

**Slide 22: Ground service differs across cabins**

Left panel with the red circle, on screen before the first line, then the contrasts.

Annotation: red circle + arrow on ground service.

- `figures/task2_drivers_cabin_type.png` (on the slide): must be on screen at the line “I’ve circled ground service”. Red circle and arrow on ground service.
- `figures/task2_drivers_traveller_type.png`, Cell 76, In [34]: cutaway when trip purpose comes up.
- **Cell 78, In [36]**: pooled contrast rows.

## Clip 23 · 17:03–17:59

**Slide 23: A good flight can still get a “no”**

Counts, then hold on the quote box while the review is read.

Annotation: real review in a plain box.

- **Cell 84, In [39]**: the Air Canada rouge row and the accuracy-by-pattern table. Lexicon shares are in Cell 83.

## Clip 24 · 18:00–19:08

**Slide 24: Read the confident mistakes**

Hold on the two quote boxes while they are read.

Annotation: two real reviews in plain boxes.

- **Cell 88, In [41]**: Dniproavia (stratified false positive), then ITA Airways (temporal false negative).
- **Cell 87, In [40]**: error counts (133 + 171 = 304) and the rating-band table for the last lines.

## Clip 25 · 19:09–20:02

**Slide 25: How do other airline studies compare?**

Slide, then the full table.

- **Cell 94**: comparability table. References are in Cell 95.

## Clip 26 · 20:03–21:04

**Slide 26: What carries over from related work?**

Stay on the slide. Optional scroll of the limitations.

- **Cell 95**: limitations and next steps.

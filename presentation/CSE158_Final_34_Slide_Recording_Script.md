# CSE 158 / 258 — Final recording script

34 slides; PowerPoint only. BLACK = SAY; BLUE = POINT TO (not spoken); GREEN = NEXT SLIDE.

## 1 · Predictive task

### Slide 1 — Airline Recommendation Prediction | 00:00–00:40

🔵 **POINT TO (do not read):** Point to Task 1, then Task 2.

**SAY:** Imagine a passenger writes a review after a flight and answers one question: would you recommend this airline? If we hide the ratings and that answer, can we recover the recommendation from the review itself? That's our first task. We also study which service ratings are associated with recommendations, and whether text can predict the recorded overall rating. Our dataset contains just over twenty-three thousand cleaned reviews across 497 airlines. Since the review already exists when we make the prediction, this is retrospective classification, not a forecast of satisfaction before a flight.

🟢 **NEXT → Slide 2**

### Slide 2 — Predictive Tasks and Feature Exclusions | 00:40–01:15

🔵 **POINT TO (do not read):** Point to allowed context/text on the left, then the rating exclusion at the bottom.

**SAY:** For task one, we predict a yes or no recommendation using the review title and body, airline, cabin, traveller type, and verification status. We leave out the overall rating and all seven service ratings because they are recorded alongside the recommendation. We'll compare course baselines with text models, using ranking, classification and probability metrics on held-out data. Task two is separate: we use service scores for diagnostic associations, and a Ridge model predicts the recorded overall score from text.

🟢 **NEXT → Slide 3**

### Slide 3 — Feature Exclusion: Implementation | 01:15–01:53

🔵 **POINT TO (do not read):** Top excerpt: lines 47–50. Bottom excerpt: lines 136–138, then 142–143.

**SAY:** First, the dataframe filter drops the rating columns. It also drops the recommendation column whenever we don't need the label. During supervised training we keep the label, but it isn't part of the feature matrix. In the second excerpt, the hybrid model checks for forbidden columns before fitting. Notice that the classifier receives X and the target separately. When we make predictions, fit is false, so we reuse the transformations learned during training. This prevents direct rating leakage, although the review itself may still contain recommendation language.

🟢 **NEXT → Slide 4**

### Slide 4 — Training, Validation and Test Splits | 01:53–02:30

🔵 **POINT TO (do not read):** Point to the two test counts and the temporal yes rates (38.77% → 23.84%).

**SAY:** We use two roughly sixty-five, fifteen, twenty splits. The stratified split keeps the positive rate close to thirty-four percent. The chronological split trains on older reviews and tests on newer ones. The positive rate drops from about thirty-nine percent in training to twenty-four percent in testing. We remove duplicate bodies before splitting, fit preprocessing on training, and select settings on validation. A few reviews on boundary dates are split across sets. Our later test diagnostics are exploratory because earlier test results helped motivate those questions.

🟢 **NEXT → Slide 5**

## 2 · Data and exploratory analysis

### Slide 5 — Dataset and Preprocessing | 02:30–03:01

🔵 **POINT TO (do not read):** Point to 23,171 → 23,046 and the 100-review cap.

**SAY:** Our data comes from the Kaggle Airline Reviews dataset, collected from airlinequality.com. Passengers volunteered their reviews, and the file contains at most a hundred reviews per airline. It's not a random sample of all passengers. We parse dates, convert ratings to numbers, normalize missing categories, and remove verification prefixes from the review text while keeping verification as metadata. After cleaning, we have 23,046 reviews. About a third recommend the airline.

🟢 **NEXT → Slide 6**

### Slide 6 — Duplicate and Rating Quality Audit | 03:01–03:40

🔵 **POINT TO (do not read):** Point to 23,049 → 23,046 in the table; then the note about missing scores and no 10s.

**SAY:** We found three more duplicate bodies after the initial full-text deduplication, and two had crossed the earlier stratified train and test split. Removing them leaves 23,046 reviews. Another data-quality issue is that the stored overall ratings range from one to nine, with no tens. Rather than use the recommendation label to infer missing tens, this version keeps the recorded targets. We cannot confirm how those values were originally collected without a source-level check. This is a limitation of our regression task, not a reason to relabel the test set.

🟢 **NEXT → Slide 7**

### Slide 7 — Missing Ratings Across Review Eras | 03:40–04:14

🔵 **POINT TO (do not read):** Left: early-era ground-service bar. Right: rating 1 and ratings 8–9.

**SAY:** Here the left plot shows missing service ratings over time, and the right shows the observed score distribution. Missingness is not uniform across review eras. For example, fields such as ground service were much less complete in earlier reviews. In the diagnostic analysis, we use median imputation and add missingness indicators so the model can distinguish a real rating from an imputed value. That avoids throwing away incomplete rows, but the missingness patterns still matter when interpreting coefficients.

🟢 **NEXT → Slide 8**

### Slide 8 — Recommendation Rates Across Groups | 04:14–04:46

🔵 **POINT TO (do not read):** Point to Business, First, Economy, then Unknown in the left chart. Mention the length statistic below.

**SAY:** Recommendation rates differ across cabin and traveller types. Business and first class are above fifty percent while economy is closer to a third. The unknown cabin group is very different: only about three percent recommend the airline. We'll come back to that because it shows why accuracy can be misleading. Negative reviews also tend to be longer. These are associations in this particular review dataset, not evidence that cabin class itself causes satisfaction.

🟢 **NEXT → Slide 9**

### Slide 9 — Temporal Shift and Unseen Airlines | 04:46–05:16

🔵 **POINT TO (do not read):** Point to 60.6%, then the 47 unseen airlines row.

**SAY:** The later test is also a substantial cold-start test. Forty-seven airlines in the test set never appeared in training, and they account for 2,793 reviews, or 60.6 percent. Because the data is capped per airline, newer and older portions have different airline mixes. The positive-class rate also changes. So we should not attribute the difference in model performance to time alone. These are multiple changes occurring together.

🟢 **NEXT → Slide 10**

## 3 · Modeling

### Slide 10 — Course Baseline Models | 05:16–05:59

🔵 **POINT TO (do not read):** Move down the baseline table; point to the objective above/below the table when discussing loss.

**SAY:** We start with six models. The majority baseline assigns the same training recommendation rate to every review, so it cannot rank them. The airline-rate baseline smooths each airline's rate toward the global rate. Metadata bias uses regularized logistic regression on context categories. Latent factors add interactions between airlines and passenger segments. Then we compare text-only logistic regression and our hybrid. The logistic objective balances classification loss against an L2 penalty. Metadata baselines are cheap but cannot read complaints. Latent factors require iterative updates and struggle with unseen airlines. Sparse text models use more features but can learn directly from the review.

🟢 **NEXT → Slide 11**

### Slide 11 — Airline–Segment Latent Factors | 05:59–06:30

🔵 **POINT TO (do not read):** Point to γₐ · γₛ in the equation, then the unseen-airline fallback and factor counts.

**SAY:** The latent-factor model comes from recommender systems. Instead of a user and item, we use an airline and a passenger segment, defined by cabin and traveller type. Each has a bias and a small vector, and the dot product captures interactions. Unlike logistic regression, this objective is non-convex. Validation selected twelve factors on the random split and eight on the temporal split. The next slide shows how we learn the parameters.

🟢 **NEXT → Slide 12**

### Slide 12 — Latent-Factor Model: Implementation | 06:30–07:10

🔵 **POINT TO (do not read):** Lines 210–217: shuffled loop and error. Lines 219–221: biases. Lines 223–225: old vector and factor updates.

**SAY:** This is the actual stochastic gradient descent loop. Each epoch shuffles the training reviews. For each row, we combine the intercept, the two biases, and the dot product to get a score. The sigmoid converts that score to a probability. Subtracting the label gives the gradient of the logistic loss with respect to the score. Next, we update the intercept and regularized biases. We save the old airline vector before updating the two factors, so both updates use the previous values. The work grows with the number of reviews, epochs, and factors.

🟢 **NEXT → Slide 13**

### Slide 13 — Text and Hybrid Models | 07:10–07:43

🔵 **POINT TO (do not read):** Point to TF-IDF on the left, the three feature blocks on the right, then the Ridge line.

**SAY:** TF-IDF uses single words and neighboring pairs, with a vocabulary limit of twenty thousand. The representation downweights terms common across reviews and normalizes each document. The hybrid combines one-hot context, sparse text features, and eight standardized domain features: two log-length features, exclamation counts, and five aviation-related word counts. The final classifier is logistic regression. The extra features are interpretable, but they increase complexity. For overall rating prediction, Ridge instead minimizes squared error with L2 regularization.

🟢 **NEXT → Slide 14**

### Slide 14 — Hybrid Model: Sparse Feature Construction | 07:43–08:20

🔵 **POINT TO (do not read):** Point to lines 111, 115, 119 (fit_transform vs transform), then line 121 (hstack).

**SAY:** The three highlighted lines are the same pattern for different representations. When fit is true, the encoder learns the context categories, the vectorizer learns the vocabulary and IDF weights, and the scaler estimates the domain-feature statistics. Otherwise, each transform reuses what was learned on the training set. At the end, the blocks are stacked as a sparse matrix. This lets us train a regularized logistic model without constructing one huge dense text matrix. The feature switches are also what make our ablation study possible.

🟢 **NEXT → Slide 15**

### Slide 15 — Validation Tuning and Negation | 08:20–08:53

🔵 **POINT TO (do not read):** Point to C = 2 and C = 4 in the table, then the two negation example sentences.

**SAY:** We use validation to choose settings rather than picking the best test score. The text classifier uses C equal to two and the hybrid uses four on both splits. One weakness is that our English stop-word filter drops negation words such as not, no and never. The sentences on the slide illustrate how opposite opinions can produce the same unigram signal. Retaining negation is a useful future experiment, but these results use the current preprocessing configuration.

🟢 **NEXT → Slide 16**

### Slide 16 — Validation-Only Hyperparameter Selection | 08:53–09:28

🔵 **POINT TO (do not read):** Point to lines 132–136: candidate values, fit(train_t1), validation AUC, best-C update.

**SAY:** Here is the hybrid tuning loop. We try four values of C, from zero point five to four. Each candidate is fitted on the training frame, then scored using validation probabilities and labels. We keep the candidate with the highest validation AUC. The text and metadata classifiers use a similar approach. Airline-rate smoothing is selected using validation log loss, and Ridge uses validation RMSE. We tune separately for the random and chronological splits, without selecting these settings from the test scores.

🟢 **NEXT → Slide 17**

## 4 · Evaluation

### Slide 17 — Stratified Test Results | 09:28–10:04

🔵 **POINT TO (do not read):** Point to Majority first, then the TF-IDF and Hybrid rows. Finish with the hybrid accuracy below.

**SAY:** Here are the random-split results. Majority has an ROC-AUC of zero point five. The airline and metadata baselines improve ranking, but the biggest jump comes from reading the review. Text-only reaches about zero point nine six four, and the hybrid reaches zero point nine seven four. The hybrid also gets about ninety-three percent accuracy. It's the strongest independently tuned classifier on this split. Average precision, log loss, and macro F1 show that this improvement isn't just about the number of correctly classified reviews.

🟢 **NEXT → Slide 18**

### Slide 18 — Temporal Test Results | 10:04–10:43

🔵 **POINT TO (do not read):** Point to metadata AUC, the two text AUCs and log losses, then the airline-rate accuracy caveat.

**SAY:** On the chronological test, metadata logistic regression drops from roughly zero point seven eight to zero point six two AUC. In contrast, both text models remain near zero point nine seven. The text-only model is slightly ahead in AUC, while the hybrid has lower log loss. So the preferred model depends on our goal. Also, the airline-rate baseline gets almost seventy-eight percent accuracy, but predicting no for everyone already gets seventy-six percent. The airline-rate macro F1 is only about zero point five seven. That's why we can't rely on accuracy alone.

🟢 **NEXT → Slide 19**

### Slide 19 — Evaluation Protocol: Metrics in Code | 10:43–11:21

🔵 **POINT TO (do not read):** Point to line 171 for the cutoff; then lines 180–185 for macro F1, ranking and probability metrics.

**SAY:** The evaluation function takes true labels and predicted probabilities. We clip probabilities for numerical stability and use a cutoff of one half to create binary predictions. Accuracy counts correct labels, while macro F1 weights both classes equally. ROC-AUC measures ranking, and average precision focuses on how well we retrieve positive recommendations. Both use the probabilities rather than binary labels. Log loss penalizes confident mistakes, and Brier score and expected calibration error help evaluate probability quality. The two-class check avoids reporting an undefined AUC for a single-label group.

🟢 **NEXT → Slide 20**

### Slide 20 — Calibration and Metric Interpretation | 11:21–11:53

🔵 **POINT TO (do not read):** Point to the reliability plot diagonal, then the ECE reductions in the caption and confusion matrix.

**SAY:** Calibration asks whether predicted probabilities match observed frequencies. We fit Platt scaling on validation, never on test. The hybrid’s stratified expected calibration error decreases from point zero one five one to point zero zero six five. The temporal text model decreases from point zero four five two to point zero zero six four. These are probability reliability measures, not ranking improvement. The confusion matrix also shows both false positives and false negatives.

🟢 **NEXT → Slide 21**

### Slide 21 — Platt Scaling: Validation-Fitted Calibration | 11:53–12:29

🔵 **POINT TO (do not read):** Point to lines 99–102 (validation fit), then lines 104–107 (the fixed transform).

**SAY:** For Platt scaling, we first convert the validation probabilities to log odds. A logistic regression then learns how to map those values back to a calibrated probability using the validation labels. The inner function applies that learned mapping to new probabilities. It does not refit using test labels. This is important because the model might rank reviews well but still be too confident. Calibration addresses the probability estimates, so we evaluate the resulting Brier score and expected calibration error separately from ranking.

🟢 **NEXT → Slide 22**

### Slide 22 — Hybrid vs. Text: Generalization | 12:29–13:09

🔵 **POINT TO (do not read):** Point to the temporal AUC difference and the 95% interval crossing zero.

**SAY:** On the random split, the hybrid has a clear numerical AUC advantage over the independently tuned text model. On the temporal split, the text model is ahead by only zero point zero zero zero three. We resample the same reviews for both models one thousand times and recompute the difference. The confidence interval crosses zero, so this procedure doesn't detect a temporal AUC difference. That isn't proof of equivalence. Reviews from one airline may be related, and our bootstrap does not account for that clustering. The simpler text model remains competitive here.

🟢 **NEXT → Slide 23**

### Slide 23 — Feature Ablation | 13:09–13:41

🔵 **POINT TO (do not read):** Point to Without domain and Without metadata, then the Without TF-IDF result below the table.

**SAY:** The ablation compares enabled feature blocks with C fixed at four. Removing the handcrafted domain features slightly increases stratified AUC, but the interval includes zero. We do not detect an AUC improvement from the domain features in this setup. Removing metadata causes a clearer drop on the random split, while removing TF-IDF causes a much larger drop. On the temporal test, text-only with the shared setting is nearly identical to the full hybrid.

🟢 **NEXT → Slide 24**

### Slide 24 — Ablation and Paired Bootstrap: Implementation | 13:41–14:20

🔵 **POINT TO (do not read):** Top: lines 249–256 (shared settings and held-out predictions). Bottom: lines 146–151 (same indices); line 153 (percentiles).

**SAY:** The top excerpt shows the ablation loop. Each configuration enables a different subset of features, while the vocabulary limit, minimum document frequency, and C stay fixed. Every model is fitted on training and evaluated on the same test reviews. In the bottom excerpt, notice that both sets of probabilities use the same resampled indices. This is what makes the bootstrap paired. We recompute the metric difference on each shared sample, then take the two point five and ninety-seven point five percentiles for the interval. This is review-level uncertainty, not airline-level uncertainty.

🟢 **NEXT → Slide 25**

### Slide 25 — Overall Rating Regression | 14:20–15:05

🔵 **POINT TO (do not read):** Point to the mean baseline and Ridge bars/table; then the rated test counts.

**SAY:** For our regression task, the baseline predicts the training mean for everyone. TF-IDF and Ridge predict the recorded overall rating instead. We choose alpha on validation, clip predictions to the recorded range of one to nine, and evaluate only reviews with observed scores. Ridge reduces RMSE from two point eight seven to two point zero nine on the random split, and from two point six nine to one point eight nine temporally. RMSE penalizes larger mistakes, and the mean absolute errors are about one point five four and one point three two rating points. There is still substantial unexplained variation. We do not reconstruct ratings.

🟢 **NEXT → Slide 26**

### Slide 26 — Passenger Subgroup Reliability | 15:05–15:47

🔵 **POINT TO (do not read):** Point to Unknown cabin recall versus accuracy, then the long-tail comparison below the plot.

**SAY:** The unknown cabin group illustrates why accuracy can mislead. Out of 193 stratified test reviews, only eight are positive. The hybrid finds just one of those eight, despite ninety-six point four percent accuracy. Economy also has higher AUC than business in this test. For the 220 reviews from airlines with fewer than ten training reviews, the hybrid reaches about zero point nine eight four AUC, compared with zero point six five six for the airline-rate baseline. Text can help when carrier history is limited. We should report subgroup size, prevalence, and recall, and be cautious with small groups.

🟢 **NEXT → Slide 27**

### Slide 27 — Recommendation-Language Robustness | 15:47–16:21

🔵 **POINT TO (do not read):** Point to the 574-review affected subset and the three TF-IDF AUC values.

**SAY:** Our robustness experiment asks whether the model depends on explicit recommendation phrases. There are 574 affected stratified test reviews. On that subset, the original text model has AUC point nine eight seven two, falling to point nine eight five nine when we mask the test reviews. Training and testing on masked text gives point nine eight six zero. The small change suggests low sensitivity to the particular templates, but we do not remove every possible recommendation expression.

🟢 **NEXT → Slide 28**

### Slide 28 — Recommendation Masking: Implementation | 16:21–17:00

🔵 **POINT TO (do not read):** Top: lines 279–284 (whitespace and changed flag). Bottom: lines 335–345 (two fitted models, three conditions and subset metric).

**SAY:** In the masking helper, the pre-defined regular expression replaces targeted phrases with whitespace and records which reviews were changed. We do not insert a special mask token that could itself become a signal. Below, two models are fitted, one on original text and one on masked text. The three conditions let us distinguish an inference-time perturbation from retraining on masked text. We calculate metrics on all reviews and on the identical affected subset. The result only tells us about the specific phrases covered by the rule, not about general language understanding.

🟢 **NEXT → Slide 29**

### Slide 29 — Service Ratings and Recommendations | 17:00–17:40

🔵 **POINT TO (do not read):** Point to the value-for-money bars/row, then compare the Economy and Business ground/cabin-service coefficients.

**SAY:** For our diagnostic task, we now allow service ratings. These coefficients come from regularized logistic models fitted separately by cabin on the full corpus. We standardize the scores, impute missing values with the median, and include missingness indicators. Value for money has a strong positive association with recommendations. Ground service has a larger coefficient in economy, while cabin service has a larger coefficient in business. These are associations conditional on the other included features. Since the ratings and verdict come from the same review form, we cannot interpret the coefficients as causal effects.

🟢 **NEXT → Slide 30**

### Slide 30 — Differences Across Cabin Classes | 17:40–18:15

🔵 **POINT TO (do not read):** Point to the cabin coefficient chart and the full-data versus training-only numbers.

**SAY:** This plot compares cabin classes. Ground service has a coefficient around one point one nine in economy versus point seven in business. The training-only analysis shows a similar difference, one point one seven versus point six two. Value for money remains positive for both. But first class has only 186 reviews in the full dataset, and service scores are correlated. A coefficient can even change sign when related predictors are included together. We should be careful not to overinterpret small groups.

🟢 **NEXT → Slide 31**

### Slide 31 — Rating–Recommendation Disagreement | 18:15–18:54

🔵 **POINT TO (do not read):** Point to 66 and 138, then 45.5% vs 48.3% in the caption.

**SAY:** Sometimes a high service score and a negative recommendation appear together. Among reviews with at least three ratings, we found 66 high-score reviews marked no and 138 low-score reviews marked yes. About 45.5 percent of the high-score negative cases mention delays or cancellations, compared with 48.3 percent overall, so that does not establish enrichment. The recorded verdict can reflect disruptions, fees, expectations or factors not summarized by the service ratings. It may also contain label inconsistencies. This is a descriptive check, not proof that a particular complaint causes the disagreement.

🟢 **NEXT → Slide 32**

### Slide 32 — Prediction Error Analysis | 18:54–19:33

🔵 **POINT TO (do not read):** Point to the La Compagnie example on the left and Germanwings on the right; finish with 324 errors.

**SAY:** The model also makes confident mistakes. One La Compagnie review describes an experience exceeding expectations, but the recorded recommendation is no even though the overall rating is nine. A Germanwings review describes friendly staff and no problems or delays, yet the model predicts no with high confidence. Negation removal is a plausible limitation here, although we cannot isolate the exact cause of one prediction. In total, the stratified hybrid makes 324 errors, including 134 false positives and 190 false negatives. Contrast cues and disruption language are common among errors.

🟢 **NEXT → Slide 33**

## 5 · Related work and conclusion

### Slide 33 — Related Airline Research | 19:33–20:14

🔵 **POINT TO (do not read):** Point to Lucini, then Our study, and finally the warning about comparability.

**SAY:** Our closest related study is Lucini and colleagues. They use LDA topic modeling on more than fifty-five thousand airline reviews and report about eighty percent recommendation accuracy. Our hybrid gets roughly ninety-three and ninety-four percent across our two splits, but different datasets and evaluation protocols make that an indirect comparison. Sezgen uses latent semantic analysis to study satisfaction themes, and Brochado uses content analysis to examine service perceptions. Their findings about staff and value connect with our own diagnostic results. We extend this line of work with rating-excluded prediction, chronological testing, and robustness checks.

🟢 **NEXT → Slide 34**

### Slide 34 — Related Methods, Limitations and Takeaways | 20:14–20:57

🔵 **POINT TO (do not read):** Point to the methods connections, then the limitations and the final takeaway.

**SAY:** The methods also connect to the course. Koren's biases and latent factors motivate our baseline. McAuley and Wang's work on review aspects helps explain why correlated service ratings matter. Hidden Factors and Hidden Topics combines text and ratings and is particularly relevant to cold start, although our task already has the review at prediction time. Our limitations include volunteered and capped reviews, possible label errors, missing scores, lost negation, exploratory test diagnostics, and review-level uncertainty. Overall, text carries most of the predictive signal, simpler text models remain competitive on later reviews, and reliability depends on the evaluation setting. Thanks for watching.

🟢 **END → Stop recording after the closing sentence.**

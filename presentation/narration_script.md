# Narration for Sable

Voice **Sable - Soft & Natural Narration**, model **eleven_v4**. Stability **0.35–0.45**, similarity boost **0.65**. Post-processing: laptop-mic EQ (110 Hz–7.5 kHz band-pass, faint pink room tone) and loudness normalised to about −16 LUFS.

3,530 spoken words. The generated Sable clips total **20:39** of speech (171 words per minute). With 1 second of silence between clips the runtime is **21:04**.

Generate one recording per plain-text block at normal speed. Do not slow the voice down. Timecodes are targets, so align the cuts to the recordings.

## Clip 01 · What goes with an airline recommendation?

Slide 1 · 00:00–00:27 · 86 words

```text
Say someone flies somewhere, writes a couple of paragraphs about it, and then ticks a box for whether they'd recommend the airline. If we hide that box, and hide every rating they gave, can a model work out the answer from what they wrote? That's the first half of this project. In the second half we open up the service ratings, and look at which ones tend to go with a yes. The data is about twenty three thousand reviews across four hundred ninety seven airlines.
```

## Clip 02 · Can we predict the verdict from the review?

Slide 2 · 00:28–01:14 · 127 words

```text
Task One first. The target is the yes or no recommendation. The allowed inputs are the airline, cabin, traveller type, route, aircraft, whether the trip was verified, and the text of the review. The date only orders the time split. No model reads it.

What it never gets is a rating. That means the overall score, all seven service scores, anything built from those, and obviously the verdict itself. They're filled in on the same form, so a model that reads them is just copying one box into another. The function on screen, task one inputs, is how we enforce that. It raises an error if you ask for a rating.

Task Two is where we use service ratings as model inputs, and only to describe associations.
```

## Clip 03 · Keep training, tuning and testing separate

Slide 3 · 01:15–02:02 · 131 words

```text
We made two splits, both sixty five, fifteen, twenty. The first is random and stratified, so about thirty four percent of every part says yes. It's a bit generous, because the test reviews come from the same years and almost all the same airlines as training.

In real life you'd train on reviews that already exist and run the model on whatever shows up next. So the second split goes by date. The test set is February to July of twenty twenty three. Yes answers go from almost thirty nine percent in training to about twenty four percent in that test.

Duplicates come out before splitting. The vocabulary, I D F weights, encoders and scalers are all fit on training only. Validation picks the settings, and nothing gets picked on test.
```

## Clip 04 · Where the reviews came from

Slide 4 · 02:03–02:42 · 107 words

```text
The file is a Kaggle scrape of Airline Quality dot com. Nobody sampled these passengers. They chose to write something. The file also stops at one hundred reviews per airline, so for a busy carrier that can mean just the last few months. We wouldn't read an airline's percentage here as how its passengers feel in general.

We started with twenty three thousand one hundred seventy one rows and dropped one hundred twenty seven duplicates. The rest is ordinary cleaning. Dates get parsed, ratings become numbers, and blank trip details become Unknown. Some reviews open with a tag like trip verified. We strip the leading verification tags.
```

## Clip 05 · The missing 10s look like stored 1s

Slide 5 · 02:43–03:36 · 160 words

```text
This is the part of the data that surprised us most. There isn't a single ten in the overall ratings. A two comes with a yes less than two percent of the time. A one comes with a yes almost twenty percent of the time. That made us suspect the stored ones mixed two groups.

So we split them by verdict. The ones that say no give cabin staff about one point seven out of five. The ones that say yes give almost four point nine, which is higher than the recommending nines. Our best explanation is that ten got saved as one somewhere in the scrape.

We left the stored column alone and added a repaired copy, where those two thousand two hundred sixty four rows become tens. It's still an inference. Someone who meant one and ticked yes gets moved too. And since the rule reads the verdict, the repaired score is banned from Task One as well.
```

## Clip 06 · Blank fields tell us something about the era

Slide 6 · 03:37–04:22 · 130 words

```text
The left chart shows how often each service score is blank. Take ground service. It's missing in about eighty two percent of reviews up to twenty fifteen, and only eight percent of the most recent group. So a blank partly tells you when someone was writing. For Task Two we fill blanks with the median and add a flag, so we don't throw rows away. The striped bar on the right is the tens we put back.

The earliest reviews are strange in another way. From two thousand two to two thousand eight, only about four percent say yes. One says, my first trip with Azerbaijan Airlines was second to none. It's marked no. We can't tell why, so we kept those rows and checked later how much they matter.
```

## Clip 07 · Recommendation rates vary across groups

Slide 7 · 04:23–05:01 · 106 words

```text
Who says yes? Business and First are both over half. Economy is about a third. And at the bottom, circled, is a group with no cabin filled in. That's nine hundred eighty eight reviews, and about three percent of them say yes. Keep that group in mind.

On the airline plot, among the two hundred fifty three airlines with at least thirty reviews, the rates run from ninety eight percent for China Southern down to about one percent for Viva Air. The year plot slides down after twenty fifteen. And people who say no write more. The median is one hundred eighteen words, against eighty six.
```

## Clip 08 · The later test is also a cold-start test

Slide 8 · 05:02–05:37 · 97 words

```text
That slide over the years looks like passengers getting unhappier. We don't think the data can say that. Because of the cap, every Lufthansa review in this file is from twenty twenty three. Same for British Airways and Delta. So if you train on older reviews, those airlines just aren't there.

About sixty one percent of the later test comes from airlines with zero training reviews. And those airlines get recommended less, about nineteen percent against thirty one. So this test changes two things at once. It's later, and it's mostly airlines the model has never seen.
```

## Clip 09 · Start with course baselines

Slide 9 · 05:38–06:22 · 124 words

```text
The baselines all come from class. Majority gives every review the training yes rate, so it can't rank anything.

Next is the airline rate, which is how often people recommended that airline in training, with some of the global rate mixed in. In the code that's the smoothing number, in the top and the bottom of the fraction. Validation picked five. Much smaller and it trusts an airline with a handful of reviews. Much bigger and it flattens real differences.

Then the metadata model, which is logistic regression with a weight for every cabin, traveller type, route and so on, and a squared penalty. It's convex and fits in seconds. But it can only add effects up, and most routes show up exactly once.
```

## Clip 10 · Let airline and segment interact

Slide 10 · 06:23–07:10 · 136 words

```text
What if the gap between Business and Economy is different for each airline? The additive model gives every airline the same cabin contrast. So this is the latent factor model from class, with the airline in place of the item, and a segment, meaning cabin plus traveller type, in place of the user. Each side gets a bias and a small vector, and the dot product is the interaction.

In the loop, the error is the predicted probability minus the answer. The biases and vectors for that row step against it and shrink a little. We copy the old airline vector first, so both vectors update from the same starting point.

Did it help? Barely. It isn't convex, you have a step size and epochs to set, and the gain on validation log loss was small.
```

## Clip 11 · Build the text-only and hybrid models

Slide 11 · 07:11–08:01 · 141 words

```text
Now the text. We count single words and neighbouring pairs, up to fifty thousand of them. Counts go through a log, words that turn up in lots of reviews count for less, and each review is scaled to length one. Then it's logistic regression. You can read the weights, but word order stops at pairs.

The hybrid is our model. It puts three blocks side by side: one hot context, the text matrix, and a few extra features, like length and counts from five word lists about delays, bags, seats, crew and fees. In build features, fit is true only for training. All three blocks share one penalty, even though their scales are very different.

For the overall score we use Ridge and clip to the rating scale. We didn't fine tune a transformer. It costs a lot more to train.
```

## Clip 12 · Validation says to keep the stopwords

Slide 12 · 08:02–08:58 · 153 words

```text
Every candidate gets fit on training and scored on validation log loss. The tuning function doesn't even take a test set.

The one we'd point to is stopwords. Removing them is pretty standard. But the scikit learn list includes not, no, never, and even would. So I would recommend, and, I would not recommend, both turn into just the word recommend. Opposite verdicts, same feature. Keeping the stopwords was better for both text models on both splits. For the hybrid on the random split, log loss goes from about point one nine to point one seven.

One annoying detail. With the default solver tolerance, log loss moved in the third decimal depending on the C P U thread count. That was enough to change which setting won, so we tightened it.

Last is the leakage audit. We shuffle every rating and the verdict, then delete those columns. Every prediction changes by exactly zero.
```

## Clip 13 · Text leads on the stratified test

Slide 13 · 08:59–09:38 · 116 words

```text
Okay, results. This is the random split, and we'll start from the bottom. Majority has an R O C area of point five. Knowing just the airline gets you to about point seven four. All the metadata together gets about point eight four, and that's as far as we got without reading the review.

Then text comes in and it jumps to about point nine six five. The hybrid is on top at about point nine eight. Log loss tells the same story, from about point four six for metadata, to point two two for text, to point one eight for the hybrid. The last column is macro F one at a cutoff chosen on validation.
```

## Clip 14 · Text holds up on the temporal test

Slide 14 · 09:39–10:25 · 130 words

```text
Same table, later test. The two text models hardly move. The hybrid still rounds to point nine eight, with text right behind it at about point nine seven. Metadata drops from point eight four to about point seven six. The airline rate falls to about point six, which makes sense, since more than half of these reviews are from airlines it's never seen.

Now the line under the table. That airline rate model gets almost seventy eight percent accuracy. Sounds fine, until you notice that saying no to everyone gets seventy six. So most of that is class balance. Macro F one gives yes and no equal weight, and there it only gets about point five seven. Picking the cutoff on validation brings it up to about point six one.
```

## Clip 15 · A high accuracy can hide weak ranking

Slide 15 · 10:26–11:15 · 134 words

```text
So why this many metrics? R O C area asks whether a random yes gets ranked above a random no. Precision recall area looks at how clean the top yes predictions are. Log loss and Brier score the probability itself, and log loss really punishes being confident and wrong. That's why we tune on it.

Then calibration, which is this figure. When the model says seventy percent, do about seventy percent of those people say yes? Perfect is the diagonal. On the left, everyone's fairly close. On the right, in the later test, the airline rate in pink and the metadata model in green drift away. Training was thirty nine percent yes and this test is twenty four, so majority is off by about fifteen points. The text models are off by about one.
```

## Clip 16 · Is the hybrid better than text alone?

Slide 16 · 11:16–12:06 · 151 words

```text
Is the hybrid actually better than text alone? One number per model can't tell you. So we resample the test reviews with replacement, score both models on the same resample, and keep the difference. Repeat that and you get an interval.

On the random split, the hybrid gains about one point of R O C area, and the interval stays clearly above zero. If we'd stopped there, the story would be that the hybrid wins.

On the later test, the gain is under two tenths of a point and the interval crosses zero. Precision recall area, log loss, and macro F one at the plain point five cutoff all do the same thing. The hybrid's still on top, but we can't claim it beats plain text on later data. What does hold up on both is the gap to metadata, about fourteen points on one and twenty one on the other.
```

## Clip 17 · Where did the random-split gain come from?

Slide 17 · 12:07–13:00 · 170 words

```text
So where did that gain come from? First we switched parts of the hybrid off. The word lists are the part we made by hand, and adding them to text made test log loss slightly worse on both splits. Metadata helps, and text plus metadata is even a hair better than the full hybrid.

And then the blank cabins from earlier. In the random test there are only one hundred ninety six of them, about four percent, and they account for seventy nine percent of the hybrid's log loss gain over tuned text. Almost none say yes. A lot of them read neutral or even positive, so text alone does badly. The hybrid just learns that a blank cabin goes with no.

That's a quirk of this file, and the later test has no blank cabins at all. Where the cabin is filled in, the gain is about one hundredth of log loss. We kept the hybrid we'd picked on validation. Switching after seeing the test would defeat the point.
```

## Clip 18 · Text predicts overall scores on both targets

Slide 18 · 13:01–13:45 · 129 words

```text
As a side task, we also predict the overall score, again with no ratings as inputs. The chart is R M S E on the repaired target, so shorter bars are better. Text Ridge is at about one point six on the random test and one point five on the later one, and it explains about seventy eight percent of the variance both times. Airline means and metadata sit around three.

On the stored target, with those tens saved as ones, the same kind of text model, tuned again for the stored scores, explains only forty eight and forty one percent. We'd be careful with that comparison. Some of the improvement is built in, because our repair uses the verdict, and the verdict is exactly what text predicts well.
```

## Clip 19 · Where do the scores hold up?

Slide 19 · 13:46–14:42 · 167 words

```text
Then we went looking for places where this breaks. Circled on the right is the airline rate baseline, on airlines with no training reviews. It gives all of them the same prediction, so it can't rank them, and its R O C area is exactly point five. Text stays near point nine seven. Business Class is harder than Economy on both splits.

What would leakage have looked like? A logistic regression on just the seven service scores gets an R O C area over point nine eight without reading a word.

The other worry is that it just finds the sentence, I would recommend. So we removed every word beginning with recommend and retrained. Log loss moved by less than a thousandth.

Dropping the early training rows does basically nothing on the later test. And for the metadata model, just knowing whether route and aircraft were filled in recovers almost everything the real values add. So it was mostly reading how completely people fill in a form.
```

## Clip 20 · Word weights show why negation matters

Slide 20 · 14:43–15:19 · 98 words

```text
These are the heaviest words in the stratified hybrid. Good, excellent and great on one side. On the other, the single biggest weight is the word not, with never a couple of rows down. Those are exactly the words the stopword list would've thrown out. Pairs then patch it up, so not bad has a positive weight.

Our favourite is the word reviews, which leans positive. Part of the reason is people writing things like, despite seeing poor reviews, we decided to book, and then liking the flight. And the biggest context weight, again, is the blank cabin.
```

## Clip 21 · Value for money has the largest association

Slide 21 · 15:20–16:17 · 158 words

```text
This is Task Two, so now the ratings are allowed. These are associations between boxes one person ticked on one form. They don't tell you what would happen if an airline changed something.

The heat map shows why it's tricky. Every pair of service scores has a correlation between about point six and point eight. Reviews that rate one service highly tend to rate the others highly too. Each coefficient is conditional on the other scores and the blank flags. Value for money is way out in front, at about two point four log odds per standard deviation. Ground service is next at about one point one, then cabin staff at point eight. To be fair, value for money is close to being a verdict already.

And this is where the repair matters. On the stored rating, food and seat comfort get negative coefficients, like better food goes with a worse score. After the repair they turn positive.
```

## Clip 22 · Ground service differs across cabins

Slide 22 · 16:18–17:02 · 128 words

```text
Same idea, split by cabin. We've circled ground service. Economy is the blue dot, and it sits to the right of Business, the green one. So ground service goes with the verdict more strongly in Economy. The gap is a bit under half a log odds per standard deviation, and its interval leaves out zero. The repaired rating shows the same thing, by about a fifth of a point.

Cabin isn't trip purpose, though. Comparing business trips with leisure, only ground service on the rating is clearly different.

We looked at twenty eight contrasts, so one or two could show up by chance. Ground service is the larger of the two cabin contrasts that show up for both targets. First Class is only one hundred eighty six reviews.
```

## Clip 23 · A good flight can still get a “no”

Slide 23 · 17:03–17:59 · 151 words

```text
Sometimes the scores and the verdict point different ways. Out of four thousand four hundred fifty five reviews with a high average, sixty eight said no. Going the other way, it's sixty two out of about nine thousand.

We'll read you one, about Air Canada Rouge. The title is, I'm clearly owed a refund. It goes, ground and flight crews were excellent. Flight was efficient and comfortable. But I'll never fly Air Canada, Rouge or otherwise, again. And near the end, it's a shame, because the flight experience itself was lovely. But this airline is a mess.

That fits the group. They mention delays or cancellations about twice as often as the high scorers who said yes, and fees or refunds almost three times as often. The hybrid got five of the twelve in our test, and two of fourteen in the opposite group. Tiny numbers, so it's just a hint.
```

## Clip 24 · Read the confident mistakes

Slide 24 · 18:00–19:08 · 179 words

```text
These are mistakes the model was really sure about. The first is Dniproavia. It says, plane was pretty old Embraer with tight legroom. Catering consisted of tea, coffee, water, all looked and smelled uninspiring. The crew was young and nice. Ticket price was a good deal. Flight was on time. Okay for fifty minute flight. The model says yes with a probability above point nine nine. The reviewer said no.

The second is I T A Airways, from the later test. It says, do not fly with them if you can avoid it. The recorded answer is yes. We kept the recommendation labels as recorded. The first is a lukewarm opinion. This one might just be a bad label, and a better model doesn't fix that.

Overall, the stratified hybrid makes three hundred four mistakes, a bit more misses than false alarms. Reviews with a repaired score between five and seven are only about one in eight of the rated test reviews, but they account for about forty four percent of those mistakes. Mixed experiences are where it struggles.
```

## Clip 25 · How do other airline studies compare?

Slide 25 · 19:09–20:02 · 145 words

```text
The closest study is Lucini and colleagues. They predict the same yes or no from twenty seven topics and report about eighty percent accuracy. Our text models are between about ninety two and ninety five. We wouldn't call that a win. It's a different corpus and a different protocol, and accuracy depends on the class balance.

Roumeliotis and colleagues took six thousand rows of this same Kaggle file and predicted the star rating with Llama and Bert. They got around thirty percent, and they also noticed there's no ten. If the tens are sitting under one, that class holds opposite opinions, but that's our inference.

Sezgen and Brochado use Trip Advisor and look for themes. Staff, value and disruption come up there too. It doesn't all match, though. Sezgen ties friendly staff to economy passengers, and we don't find a bigger staff coefficient in Economy.
```

## Clip 26 · What carries over from related work?

Slide 26 · 20:03–21:04 · 176 words

```text
On methods, McAuley and colleagues point out that aspect ratings move together, and ours do too. Wang and colleagues infer aspect scores from hotel review text and the overall rating, which could help with our blank fields. Koren's biases and factors are our latent factor baseline, and for us the biases did nearly all of the work. Hidden Factors as Topics also mixes text with ratings, but it predicts for a user and item without seeing that review. We read the exact review we're scoring.

That's also the main limit. This recovers an opinion somebody already wrote down. The reviews are volunteered and capped, some labels look wrong, and the tens are our inference. Next, we'd want to try a transformer, and a hand check of a few hundred conflicting rows.

What we'd take away is that the wording carries most of the verdict, on the random test and on airlines the model never saw. And that a stopword list, some missing tens and one blank field changed what we could honestly claim. Thanks for watching.
```

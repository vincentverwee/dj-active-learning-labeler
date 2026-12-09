# Energy study

Back to the [README](../README.md). How the energy model works:
[how-it-works.md](how-it-works.md#energy-model). Short log:
[experiments.md](experiments.md).

**Why the baseline and model numbers differ between sections.** Each test
scores on a different set of tracks, so the numbers are not comparable across
tests, only within one table:

| Test | Scored on | Most common level | Current model |
|---|---|---|---|
| First energy test | 69 own labels | 49% | 48% (fingerprint) |
| Model check | 484 own labels, song-grouped 5-fold CV, 1 run | 54% | 65% |
| Energy features retest | same 484, 5 repeats of the 5 folds | 54.0% | 63.9% |
| Frozen test set | 60 own labels, never trained on | 38% | 60% |

The model check's 65% and the retest's 63.9% are the same model setting on the
same 484 labels: one run of the folds against the average of five.

## Energy levels and label leakage

Most energy folders were filled by an early BPM/loudness formula, not by my ear.
I added 18 measured features (BPM, loudness, drum density, brightness, bass; on
the whole track and on the drops) and tested honestly: trained on the library,
scored **only** on 69 tracks whose energy I chose myself.

| Approach | Matches my choice |
|---|---|
| Always the most common level | 49% |
| Sound fingerprint | 48% |
| Measured features | 49% |
| Both | 48% |

No model beat the baseline. The bottleneck was the labels: they described the
formula, not my ear. So I let the model learn from my own labels (each one left
out and predicted):

| Training labels | Matches my choice |
|---|---|
| Formula labels only | 48% |
| My labels count normally | 55% |
| My labels count 5x | 59% |
| Only my labels, where there are enough | 64% (50 measurable) |

Now built in: my labels count 5x, and from 20 own labels in a genre, energy for
that genre learns only from me. With only 69 test tracks, these numbers are
indicative.

## Testing my own hypothesis

I hear trance as more energetic than its average suggests: long breakdowns, then
a big drop. So I fingerprinted the 3 most intense 15 s sections of each track
and added structure features (breakdown share, drop/break contrast, number and
length of breaks). Tested on 231 of my own energy labels from genre rounds,
leave-one-out per genre:

| Fingerprint | Matches my energy choice |
|---|---|
| Normal fingerprint | 53.2% |
| Drops only | 51.5% |
| Normal + drops | 52.8% |
| Normal + structure | 54.1% |

All within noise, so not adopted. The surprise: the structure measure said
eurodance has *more* breaks than trance (24% vs 11% of the track), the opposite
of what you hear. It used loudness, but a trance breakdown isn't quieter; only
the kick drops out. Retested with 484 labels in [Energy
features](#energy-features-retested-with-484-labels); detecting breaks via the
kick is still open. Details: [experiments.md](experiments.md).

## Compare mode: energy by pairs

Picking a level 1/2/3 for one track is hard to do consistently: the answer
depends on what I just heard. Saying which of two tracks has more energy is
easier and steadier. The Trainer's **Compare** tile asks exactly that, for two
tracks from the same genre folder ("which has more percussion?" for Hardgroove).
Both play from their loudest 15 seconds, so I never compare an intro with a
drop. The app finds that window itself (Web Audio: RMS per second, loudest 15 s,
cached). ↑ flips between A and B at the same spot after the drop. ← / → / ↓
answer A, B or "about the same"; S skips. Nothing about the levels or the model
shows until I've answered, because a number on screen anchors the answer.

**Scores: Bradley-Terry.** Each answer is a game: the louder track wins, "same"
is a draw (half a win each). Per genre, a Bradley-Terry model turns the games
into one score per track plus a standard error. A weak Gaussian prior (SD 2
logits) centred on the old energy model's out-of-fold guess keeps tracks with
few comparisons sensible. With 3-5 comparisons, my answers outweigh it. The same
fit runs in the browser (live, after every click) and in Python
(`sorter/vergelijk.py`). Both are checked against one shared fixture.

**Picking pairs (active learning).** The next pair has two tracks whose scores
are *close* relative to their uncertainty: that's the pair whose answer I can't
predict, so it teaches the most. Coverage comes first: while any track in the
genre has fewer than 3 comparisons, no track gets a 6th. In every 5 pairs, 1 is
random and looks just like the others. Only those random pairs measure the model
honestly. About 1 in 10 is a blind retest of a pair I answered at least 3 days
ago, which measures how consistent I am (the ceiling for any model).

**From scores to levels.** `appdata.py maak` refits the scores from
`vergelijkingen.csv` (append-only; paths follow moves through
`_verplaatslog.csv`). Then, per genre, a regression learns to predict the score
from the audio fingerprint: scaler → PCA (≤12 components, since there are only
tens of compared tracks) → RidgeCV, with out-of-fold R² reported per genre. Its
target uses a neutral prior, so it learns from my answers and not from the old
model. New inbox tracks get a predicted score. Cut points on the score keep
today's folder sizes. A genre only switches to score-based levels after 100
comparisons and 40 tracks with 3 or more each, only if the regression beats the
mean (out-of-fold R² > 0), and only if it does no worse than the old classifier
on its test-set tracks. Nothing moves automatically: **Apply levels** lists the
tracks that would change level. Checked ones become normal marks, so they're
moved with Verplaats, logged and undoable.

**A fixed test set.** 60 of my own labels, spread over genre × level, were
frozen in `testset.csv` and are never trained on, not even by the genre model.
Each maak reports the old classifier vs the score-based levels on that set
(exact and within one level), plus how often each orders the random pairs the
way I did.

| On the test set (60 tracks) | Exact level | Within one level (uninformative) |
| --- | --- | --- |
| Old energy classifier | 36/60 (60%) | 56/60 (93%) |
| Score-based levels | no comparisons yet | no comparisons yet |

Exact match is the metric that counts. Always guessing the most common level
already gets 95% within one level (see the [model
check](results.md#model-check-overfitting-learning-curve-settings)): most genres
have only 2-3 levels, so a miss can hardly be more than one level off, and that
column can't separate good from bad.

## Energy features: retested with 484 labels

The earlier feature tests were small (69 and 231 own labels) and set up
differently from the live model. With 484 own energy labels I reran them under
the model check rules: scored only on my own labels, 5-fold cross-validation
grouped by song, 5 repeats, exact level only. Every option is compared with the
current model on the same rows and the same folds, and only counts as better if
it is ahead on average **and** in at least 20 of the 25 folds
(`sorter/portfolio/energy_study.py`, about 3 minutes in WSL).

<picture><source media="(prefers-color-scheme: dark)" srcset="img/model-check/energy-study-dark.png"><img alt="Exact energy accuracy per feature option vs the current model" src="img/model-check/energy-study-light.png" width="860"></picture>

| Option | Exact level | vs current, same folds | Folds ahead |
|---|---|---|---|
| Always the most common level | 54.0% | | |
| **Current model** (fingerprint, PCA 32) | **63.9%** | | |
| 18 measured features alone | 62.2% | −1.7 pts | 9/25 |
| … trained on my labels only | 62.3% | −1.8 pts | 9/25 |
| Fingerprint + 18 features | 63.9% | 0.0 pts | 5/25 |
| … trained on my labels only | 64.2% | +0.2 pts | 12/25 |
| Fingerprint + drop fingerprint | 64.5% | +0.5 pts | 11/25 |
| Fingerprint + structure | 64.1% | 0.0 pts | 4/25 |

**Conclusions.**
- **Nothing beats the current model,** so nothing was adopted.
- **The 18 features now beat the baseline** (62% vs 54%; with 69 labels they
  didn't), but they stay below the fingerprint: they measure part of what it
  already hears.
- **Formula leakage checked.** The old energy folders came from a formula on
  these same features, so I also trained them on my own labels only. No change
  (62.2% vs 62.3%). Training the plain fingerprint model on my labels only gives
  the same +0.2 as adding the features to it.
- **Drop fingerprint:** helps in some genres and hurts in others (Feest 62% vs
  56%, UK Garage 84% vs 77%, House 53% vs 60%). That's noise, not a pattern.
- **Caveat:** the added features share the current model's strong regularisation
  (C 0.003, fixed beforehand). For the 18 features and structure most folds came
  out tied: they hardly change a prediction. A looser setting might use them
  more, but choosing it after seeing these results would be tuning on the same
  folds.
- **Test set: not used.** The rule was fixed before any result: only the best
  option (drop fingerprint, 64.5%) gets one look at the 60 test-set tracks,
  testset look #2 (`energy_study.py final`, which refuses to run twice). It
  hasn't been run yet, because kick-based break detection may join the options
  first.

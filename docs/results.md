# Results and model check

Back to the [README](../README.md).

## Genre results

**Genre accuracy: 76.7%**, 5-fold cross-validation, 1,929 tracks. DJ sets are
left out, because that folder is sorted by length, not by sound, and so is a
friend's remix folder the model never trains on. Vinyl Classics count as House
and my Ravermeister compilations as 90s Rave. With folds
grouped by song (no remix of a song in both training and test) it is 74%; see
the [model check](#model-check-overfitting-learning-curve-settings).

![Genre confusion matrix](img/confusion-matrix.png)

| | musicnn | + Discogs-EffNet |
|---|---|---|
| Genre accuracy | 62% | 67.6% |
| Accuracy, most confident 30% | 91% | 95% |
| Auto-accepted when my label is right | 79% | 83% |

The library has since grown: 72.8% at 1,676 tracks (Hardgroove from 12 to 80),
76.1% at 1,893 (90s Rave from 118 to 263, mostly Ravermeister classics),
76.7% at 1,929 (Drum & Bass from 39 to 74: 38 low-bitrate tracks replaced by
bought ones, plus new classics).

Strongest genres: Reggae & Dub 96%, 90s Rave 91%, Downtempo 91%, Drum & Bass
89%, Techno 88%, Trance 81%, House 80%, Meezingers 80%.

Known confusions: Acid → Techno 50%, Bassline → UK Garage 39% (the other way
14%), Feest 22% and Remixes 25% right (party folders = crowd moment, not one
sound). Drum & Bass used to drift to Downtempo (31%); with the new folder that
is 1%.
Leftfield has only 22 tracks, too few to judge.

Why these numbers differ from the model check below: this section uses
plain 5-fold cross-validation on the whole library (`maak_figuren.py`); the
model check uses song-grouped folds and leaves out the 60 test-set tracks. So
Acid → Techno is 50% here and 44% there, and Feest is 22% here and 19% there.
The model check also keeps Vinyl Classics and Ravermeister as their own folders,
the way the sorter trains.

What I tried, in order: [experiments.md](experiments.md).

## Reading the map

t-SNE keeps neighbours together; the axes and the distances between far-apart
clusters mean nothing.

- Acid sits inside Techno (Acid → Techno 50%); Hardgroove (80 tracks) forms its
  own cluster next to it.
- The party folders (Eurodance, Remixes, Feest) overlap: they describe a moment
  in the night, not one sound.
- The tight trance group is modern uplifting Extended Mixes; older trance
  spreads through the middle towards 90s Rave.
- Reggae & Dub is completely separate.

## Model check: overfitting, learning curve, settings

`sorter/portfolio/model_check.py` checks both models without changing them
(about 3 minutes in WSL). The 60 test-set tracks are never used, not even to
pick settings. Everything is 5-fold cross-validation on the training data,
**grouped by song**: versions and remixes of one song (a song key from the title
without remix/edit/bootleg parts) always land in the same fold. Plain folds run
alongside, and the difference is the "same song leak". Energy is trained the way
the model trains it, but scored only on my own labels (757 tracks).

<picture><source media="(prefers-color-scheme: dark)" srcset="img/model-check/model-check-1-overfitting-dark.png"><img alt="Training vs out-of-fold accuracy for genre and energy" src="img/model-check/model-check-1-overfitting-light.png" width="640"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="img/model-check/model-check-2-learning-curve-dark.png"><img alt="Learning curves for genre and energy" src="img/model-check/model-check-2-learning-curve-light.png" width="760"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="img/model-check/model-check-3-settings-sweep-dark.png"><img alt="Out-of-fold accuracy for C and PCA settings" src="img/model-check/model-check-3-settings-sweep-light.png" width="860"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="img/model-check/model-check-4-confusion-dark.png"><img alt="Genre confusion matrix" src="img/model-check/model-check-4-confusion-light.png" width="640"></picture>

**Conclusions.**
- **Genre:** 74% out-of-fold against 89% on its own training data, so it
  overfits despite strong regularisation. The current setting (C 0.003, PCA 256)
  is the best in the sweep (74%), so this isn't a tuning problem.
- **Genre learning curve:** it still rises, but slowly (+1.1% from 80% to 100%
  of the data). More folder labels of the same kind help little. What limits it are
  the boundaries the audio can't hear: Acid lands in Techno 44% of the time;
  Leftfield & Breaks splits over Rave classics and Downtempo; UK Garage and
  Bassline swap; and the three 01 folders (Feest only 19% right) are a split by crowd, not by sound. Vinyl Classics lands
  in House 39% of the time, as expected: that folder is an era, not a sound.
- **Energy:** the weak spot. 62% against 56% for always guessing the most common
  level, while my own labels are fitted at 94%. The curve is
  flat now (+0.9%) at 757 own labels, so more labels of the same kind won't help;
  pair comparisons (Compare mode) are the next lever.
- **Smaller energy setting:** PCA 8 scored 64% (+2.5%), but that's about 19 of
  757 tracks and the best of 28 settings tried, so I haven't switched to it.
- **One-time test-set check:** to settle the PCA 8 question, I ran a single test
  with the rule fixed beforehand. Both energy models were trained exactly as the
  sorter trains them, scored once on the 60 test-set tracks, and PCA 8 would
  only replace PCA 32 if it got more levels exactly right. It didn't (see the
  table below), so the energy model stays at PCA 32. This was one
  decided-in-advance test, not tuning; no other setting has touched the test set
  (`sorter/portfolio/testset_energy.py`). PCA 8's cross-validation edge didn't
  hold up: picking the best of 28 is optimistic.

| Energy on the test set (60 tracks) | Exact level | Within one level (uninformative) |
| --- | --- | --- |
| Current model (PCA 32) | 36/60 (60%) | 56/60 (93%) |
| PCA 8 | 33/60 (55%) | 57/60 (95%) |
| Always the most common level | 23/60 (38%) | 57/60 (95%) |

- **Same song leak:** small (+0.5% genre, +0.7% energy), because only 101 songs
  have more than one version. The title-based key also joins a few different
  songs that share a title, which makes the grouped score a little stricter, not
  kinder.

# Experiment log

Short notes on what I tried, in order. Details and tables are in
[results.md](results.md) and [energy-study.md](energy-study.md).

## 4 December 2026

- **Second model added.** Discogs-EffNet (embedding + 400 style scores) next to musicnn.
  Genre accuracy 62% → 67.6%; the most confident 30% went from 91% to 95% correct.
- **Labeling app in the loop.** Labeled 60 tracks the model was least sure about: 69.1%.
- **Batch effect fixed.** An island of 82 tracks from every genre turned out to be a
  processing artifact in their musicnn fingerprints. Re-fingerprinted them: the island
  disappeared, accuracy 69.2%.
- **Energy features tested (negative result).** 18 measured features (BPM, loudness, drum
  density, brightness, bass) did not beat "always the most common level" (49%) on 69 tracks
  whose energy I chose myself. The labels, not the features, were the problem.
- **Learning from my own labels.** My labels weighted 5x: 48% → 59%; only my labels where
  there are enough: 64%. Built in: 5x weight, and only my labels from 20 per genre.
- **Genre rounds.** `ronde <genre>` puts ~40 copies of one genre, spread over its energy
  levels, in `_Luisteren`, so I label one genre consistently in one sitting. Every decision
  becomes my own label. After six rounds (~240 labels): genre accuracy 70.2%.
- **Drop fingerprint and track structure (negative result).** Idea: energy is judged on an
  average, but trance has long breakdowns while eurodance stays constant. I also found that
  the normal fingerprint samples 15 s at 25/50/75% of the track, and 50% often lands in a
  trance breakdown. Built two things: (1) the same models on the 3 most intense 15 s sections
  (loudness per second, at least 30 s apart); (2) structure features: breakdown share,
  drop/break contrast, number of breaks of 8 s or longer, longest break, position of the
  first drop. Tested on 231 of my own energy labels from genre rounds, leave-one-out per
  genre:

  | Fingerprint | Matches my energy choice |
  |---|---|
  | Normal fingerprint | 53.2% |
  | Drops only | 51.5% |
  | Normal + drops | 52.8% |
  | Normal + structure | 54.1% |

  Trance vs eurodance (49 labels): 82% → 84% with structure. All differences are within
  noise, so nothing was adopted.

  Surprise: the structure measure said eurodance has *more* breaks (24% vs 11% of the track)
  and more contrast (4.5 vs 1.2 dB) than trance, the opposite of what you hear. Likely cause:
  the measure used loudness, but a trance breakdown isn't quieter (pads and supersaws stay
  loud); only the kick drops out. Next attempt: detect breaks via kick / low-frequency energy.
- **V = verwijderen.** Junk and wrong downloads are set aside in `_Verwijderen (mag weg)`,
  never deleted, and can be undone.

## 5 December 2026

- **Energy features retested with 484 labels (negative result).** Same options as above plus
  the 18 features, now under the model check rules (song-grouped 5-fold CV, 5 repeats, exact
  level, paired per fold against the current model). Current 63.9%, baseline 54.0%; best option
  fingerprint + drop fingerprint 64.5%, ahead in only 11 of 25 folds. Training the features on my
  own labels only (to rule out formula leakage) changed nothing. Not adopted; test set not used.
  Table in [energy-study.md](energy-study.md), script `sorter/portfolio/energy_study.py`.

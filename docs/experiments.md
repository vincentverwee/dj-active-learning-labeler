# Experiment log

Short notes on what I tried, in order. Details and tables are in [results](results.md).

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
  becomes my own label.
- **V = verwijderen.** Junk and wrong downloads are set aside in `_Verwijderen (mag weg)`,
  never deleted, and can be undone.

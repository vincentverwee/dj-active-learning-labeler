# Results

All numbers come from my own library (about 1,600 tracks), so they measure how well the model
copies my sorting, not an objective truth.

## Genre

**70.2% accuracy**, 5-fold cross-validation, 1,625 tracks. DJ sets (`11 Sets & Mixes`) are left
out: that folder is sorted by length, not by sound.

![Genre confusion matrix](img/confusion-matrix.png)

| | musicnn | + Discogs-EffNet |
|---|---|---|
| Genre accuracy | 62% | 67.6% |
| Accuracy, most confident 30% | 91% | 95% |
| Auto-accepted when my label is right | 79% | 83% |

After labeling 60 uncertain tracks with the app: 69.1%. After fixing the batch effect: 69.2%. After six genre
rounds (~240 own labels): 70.2%.

Strongest genres: Reggae & Dub 97%, Downtempo 90%, Techno 84%, 90s Rave 81%. Hardgroove has
only 12 tracks, too few to judge.

## Reading the map

![Library map](img/library-map.png)

t-SNE keeps neighbours together; the axes and the distances between far-apart clusters mean
nothing.

- **Techno** is on top, with Acid and Hardgroove mixed in. The model hears acid as techno with
  a 303 line: Acid → Techno 56%.
- **The party zone** (Eurodance, Remixes, Feest) overlaps. Those folders are about the moment
  in the night, not only about sound.
- **Trance** flows into 90s Rave.
- **UK Garage and Bassline** share a cluster (Bassline → UK Garage 35%).
- **House** is the band in the middle.
- **Sing-alongs** (Meezingers) cluster as "songs".
- **Downtempo** sits with Leftfield and calm Drum & Bass (D&B → Downtempo 30%).
- **Reggae & Dub** is completely separate.

## Debugging a batch effect

The map showed an island of 82 tracks from every genre, far away from everything else. They
didn't sound alike, so something else connected them.

- File format, sample rate and length: normal.
- Only the musicnn part of their fingerprints differed.
- Re-fingerprinting gave identical vectors for normal tracks (cosine similarity 1.000) and
  slightly different ones for the island tracks (0.998). They had been fingerprinted earlier
  with slightly different processing.

![Batch effect before and after](img/batch-effect.png)

After re-fingerprinting the 82 tracks, the fake cluster disappeared and they moved back among
their own genres. Genre accuracy barely changed (69.1% → 69.2%): the artifact distorted the
map more than the classifier. The small clump left over is real: DJ Shadow alternate takes of
the same songs.

## Energy levels and label leakage

Most energy folders were filled by an early BPM/loudness formula, not by my ear. I added 18
measured features (BPM, loudness, drum density, brightness, bass; on the whole track and on
the drops) and tested honestly: trained on the library, scored **only** on 69 tracks whose
energy I chose myself.

| Approach | Matches my choice |
|---|---|
| Always the most common level | 49% |
| Sound fingerprint | 48% |
| Measured features | 49% |
| Both | 48% |

No model beat the baseline. The bottleneck was the labels: they described the formula, not my
ear. The fix was to learn from my own labels (each one left out and predicted):

| Training labels | Matches my choice |
|---|---|
| Formula labels only | 48% |
| My labels count normally | 55% |
| My labels count 5x | 59% |
| Only my labels, where there are enough | 64% (50 measurable) |

Now built in: my labels count 5x, and from 20 own labels in a genre, energy for that genre
learns only from me. With n = 69 these numbers are indicative, not precise.

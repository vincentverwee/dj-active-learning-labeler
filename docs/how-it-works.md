# How it works

## The fingerprint

Every track gets a fingerprint of 3,686 numbers, made by three pretrained models (I don't
train these, I only use their output):

| Part | Numbers | What it captures |
|---|---|---|
| musicnn (MSD + MTT) | 2,006 | general music tags: instruments, mood, rhythm |
| Discogs-EffNet embedding | 1,280 | the sound as a model trained on Discogs releases hears it |
| Discogs style scores | 400 | how much the track sounds like each of 400 Discogs styles |

Fingerprints are computed once per track and stored next to the sorter (not in this repo).

## Genre model

`StandardScaler → PCA (256 components) → logistic regression (C=0.003)`, trained on the
whole library. The label of a track is simply its folder: `03 Techno/2 Driving/x.mp3` is
genre `03`, energy `2`. The strong regularisation (small C) keeps it from memorising 3,686
numbers for ~1,600 tracks.

## Energy model

One small model per genre: `StandardScaler → PCA (32) → logistic regression`, trained only on
tracks of that genre that have energy subfolders.

- My own labels (tracks where I chose the energy in the app) count **5 times** as heavily.
- From **20 own labels** in a genre, energy for that genre learns **only** from my labels.
  Most energy folders were first filled by an old BPM/loudness formula, so the folder labels
  are noisy (see [results](results.md#energy-levels-and-label-leakage)).

## Decision rule for a new track

1. **Opinion 1, name-based:** Claude reads artist and title and picks a genre.
2. **Opinion 2, sound:** the genre model gives a probability for every genre.
3. If opinion 1 is among the sound model's **top 2**, or gets **at least 20%**, the track is
   moved. The energy model picks the energy folder.
4. Otherwise the track goes to `00 Inbox\_Luisteren` with both opinions written to
   `_training.csv`, and I decide in the labeling app.

The classifier is not saved: it retrains from the folders on every run. So when I move a track
myself, the next run learns from it.

Every move is written to a log (`run;tijd;oud pad;nieuw pad;reden`), and `undo` puts a whole
run back.

## Genre rounds

`sorteer.py ronde <genre>` copies about 40 tracks of one genre into `_Luisteren`, spread over
its energy levels. I label them in one sitting, which keeps my choices consistent. The app
shows "Genre round: 03 Techno, 40 tracks" and makes the energy buttons big, because energy is
mostly what I judge there. After "verwerk de antwoorden" (`sorteer.py luister`), every
decision is stored as my own label and weighs 5x in training.

## The labeling app (`app/index.html`)

One HTML file for Chrome or Edge: File System Access API, Web Audio, no server, no install.
It never moves, renames or deletes audio; it only writes `training_antwoorden.csv`.

1. Open `app/index.html`, click **Open folder…** and pick the library root (the app finds
   `00 Inbox\_Luisteren` and reads the genre folders) or `_Luisteren` itself (then
   **Library…** loads the genre folders).
2. The app remembers the folder (IndexedDB). Next time it opens by itself, or shows
   **Reopen …** when Chrome wants the permission confirmed again.
3. Files start with a code: `N01…` are real tracks the sorter wasn't sure about, `T01…` are
   copies for training or a genre round. Unanswered tracks come first, by code.
4. **Refresh** (button, R or F5, and automatically when the tab gets focus) rescans the folder
   and `_training.csv`: new tracks appear, missing ones disappear, answers stay. When the
   answers file is gone (processed), the app starts fresh.

### The screen

- **Track list** on the left: Open and Done, with a dot per track (grey open, green answered,
  amber X, red V). Click to jump.
- **Waveform** coloured like rekordbox (red = bass, green = mids, blue = highs). Playback
  starts at the drop: the first part after 15% that is nearly as loud as the loudest part, or
  30% if there is none. A track you come back to continues where you left it.
- **now / model / answer**: the current folder, the model's guess and my answer. `reden` from
  `_training.csv` is the grey hint under the file name.
- **Energy buttons** for the answer's genre, with the real folder names (`1 Warm-up`,
  `3 Piek & Hard`). A click saves and goes to the next track.
- **Genre grid**: one tile per top folder, coloured by family. White outline = "now",
  blue dot = "model". Click a tile, then its subfolder (01 → Feest / Meezingers / Remixes) and
  its energy; the last click saves. Genres without subfolders save straight away. Also
  **X Nakijken** (decide later) and **V Verwijderen** (wrong download or junk: processing
  moves it to `_Verwijderen (mag weg)`, nothing is deleted).

### The map panel

When `_Luisteren` holds a `_kaart.json`, the app shows a map next to the player (under it on
narrow screens). The app reads the file on load and on every refresh; without it, the panel is
hidden.

- **The map:** every library track as a small dot, in the same family colours as the genre
  tiles. The current track is a big white dot with a blue ring; the other open tracks in
  `_Luisteren` are small white outlines. Hover a dot for its name, genre and energy level.
  Scroll to zoom, drag to pan, double-click for the whole map; the map centres on each new
  track.
- **kleur: genre / energie:** in energy mode, the tracks of the current track's "now" genre
  (or the model's top genre) are coloured low / mid / peak (blue / orange / red) and
  everything else fades to grey. Useful in genre rounds: you see where this track sits among
  the warm-up and peak tracks of its genre.
- **Model thinks:** the model's top 3 genres with their probability.
- **Energy:** the model's probabilities for levels 1/2/3 in the "now" genre (falls back to the
  top genre).
- **Sounds most like:** the 5 nearest library tracks, with genre, energy level and similarity.
  Click one to highlight its dot.

`_kaart.json` is written by the sorter (`sorteer.py kaart`): a t-SNE projection of all
fingerprints scaled to 0-100, and for each track in `_Luisteren` its position, the model's
genre and energy probabilities and its 5 nearest neighbours by cosine similarity (on the
standardised fingerprints, reduced to 50 dimensions with PCA). Format, with
a made-up example in [`examples/_kaart.json`](../examples/_kaart.json):

```
{ "gemaakt": "2026-12-04T16:49:00",
  "genres": { "03": "03 Techno", "01-Feest": "01 Feest & Populair/Feest", ... },
  "bibliotheek": [ [x, y, genreCode, energie, naam], ... ],
  "luister": { "T01": { "x": 32.1, "y": 74.5,
                        "genre_kans": [["03", 0.897], ["06", 0.051], ["08", 0.013]],
                        "energie_kans": { "03": [["1", 0.15], ["2", 0.506], ["3", 0.343]] },
                        "buren": [[naam, genreCode, energie, similarity], ...] } } }
```

The positions are a picture, not a measurement: t-SNE keeps neighbours together, but distances
between far-apart clusters mean nothing.

### Keys

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | back / forward 10 s |
| ↑ / ↓ | forward / back 25% |
| K | skim: 8 s each at 20, 40, 60 and 80% |
| Enter | save the answer shown (starts as "now") and go to the next unanswered track |
| M | take the model's suggestion |
| 1 / 2 / 3 | energy |
| G or / | genre search (aliases such as `dnb`, `ukg`, `hg`, `90s` are in `ALIASES` at the top of the script) |
| N | note |
| Backspace | back to the track you were on before |
| S | skip to the next unanswered track |
| X / V | not sure (later) / verwijderen |
| Esc | close the panel |
| R / F5 | refresh |
| ? | hide / show the key list |

### CSV files

Both use `;` and UTF-8 with BOM (so Excel opens them). Made-up examples are in
[`examples/`](../examples).

Input `_training.csv`, written by the sorter:

```
code;bestand;nu_genre;nu_energie;model_genre;model_energie;origineel;reden
```

`bestand` is relative to `_Luisteren`; `origineel` is for the sorter and ignored by the app;
empty values show as `-`.

Output `training_antwoorden.csv`:

```
code;bestand;genre;energie;opmerking;tijd
```

`genre` is a folder path (`08 Eurodance`, `01 Feest & Populair/Feest`), `X` (later) or `V`
(verwijderen); `energie` is `1`, `2`, `3` or empty.

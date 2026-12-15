# Active-learning DJ library sorter

A sorter that learns how I file my DJ library by ear, and only asks me about
the tracks it isn't sure of.

**What this shows.** End-to-end machine learning on real, messy data (my own
DJ library of 2,325 tracks): audio embeddings, a scikit-learn classifier and a
human-in-the-loop labeling app. Honest evaluation: song-grouped
cross-validation, a frozen test set and decision rules fixed in advance. Along
the way I found and fixed a data artifact and a label-leakage problem.
Stack: Python, scikit-learn, vanilla JavaScript.

![Labelled map of my DJ library](docs/img/library-map-labeled.png)

*1,929 tracks from my DJ library (DJ sets left out), placed by their audio fingerprint (musicnn +
Discogs-EffNet, t-SNE) and coloured by the folder I sorted them into. The
labels explain why each cluster forms.*

> **Note:** script names, data files and comments are in Dutch. The main ones:
> `maak` = make (write the app data), `leer` = learn (fingerprint the library),
> `onzeker` = unsure, `mappen` = folders, `bibliotheek` = library, `menselijke_labels` = human
> labels, `vergelijkingen` = comparisons, `keuzes` = choices, `niveau` = energy
> level, `twijfel` = doubt, `voorstel` = suggestion, `eigen` = own (I labeled
> it), `KLAAR` = done.

## Key results

| What | Result |
|---|---|
| Genre, 5-fold cross-validation grouped by song, 1,875 tracks | **74%** (plain folds, whole library: 76.7%) |
| Energy level, scored only on my own 757 labels, song-grouped CV | **62%** vs 56% for always guessing the most common level |
| Energy level, frozen test set of 60 own labels (never trained on) | **60%** (36/60) vs 38% (23/60) for the most common level |
| What did not work | 18 measured audio features, a drop fingerprint and structure features: none beat the current energy model (best +0.5 pts, ahead in only 11 of 25 folds) |

*Note on numbers that differ between sections:* the map and confusion matrix (76.7%,
Acid → Techno 50%) use plain folds on the whole library; the model check
(74%, Acid → Techno 44%) uses song-grouped folds and leaves out the test set.
The energy baseline is 49%, 56% or 38% because each test scores a different set
of tracks (69 labels, 757 labels, 60 test-set tracks). Details:
[docs/results.md](docs/results.md) and
[docs/energy-study.md](docs/energy-study.md).

## Three stories

**1. A batch effect hidden in the data.** The map showed an island of 82
tracks from every genre, far from everything else. They didn't sound alike, so
something else connected them. File format, sample rate and length were normal;
only the musicnn part of their fingerprints differed. Re-fingerprinting gave
identical vectors for normal tracks (cosine similarity 1.000) and slightly
different ones for the island (0.998): those tracks had been fingerprinted
earlier with slightly different processing. After re-fingerprinting them, the
fake cluster disappeared and they moved back among their own genres. Genre
accuracy barely changed (69.1% → 69.2%): the artifact distorted the map more
than the classifier. The small clump left over is real: DJ Shadow alternate
takes of the same songs.

![Batch effect before and after](docs/img/batch-effect.png)

**2. Label leakage in the energy labels.** Most energy folders were filled by
an early BPM/loudness formula, not by my ear, so they described the formula.
Scored only on 69 tracks whose energy I chose myself, no model beat "always
the most common level" (49%), not even 18 measured features. When my own labels
counted 5x in training, the match went from 48% to 59%; training only on my
labels where there are enough gave 64% (indicative, with 69 test tracks).
Later, with 484 labels, I trained the features on my own labels only to rule
out formula leakage: no change (62.2% vs 62.3%).
[Full study](docs/energy-study.md).

**3. Active learning with Bradley-Terry comparisons.** The app's Trainer runs
rounds of 40 per genre: 20 tracks the model doubts most, 10 from other genres
it links to this one, and 10 random as a control. Because picking an energy
level 1/2/3 is hard to do consistently, Compare mode asks instead which of two
tracks has more energy. A Bradley-Terry model turns the answers into a score
plus a standard error per track, and the next pair is the one whose answer is
hardest to predict; 1 in 5 pairs is random, to measure the model honestly, and
about 1 in 10 is a blind retest of my own consistency. A genre only switches to
score-based levels after rules fixed in advance (enough comparisons, a
regression that beats the mean, no worse on the test set); none has been scored
on the test set yet. [Details](docs/energy-study.md#compare-mode-energy-by-pairs).

## How it works

```mermaid
flowchart LR
    LIB["My library folders<br/>genre folder = genre label<br/>1/2/3 subfolder = energy label"]
    EMB["Pretrained audio models<br/>musicnn + Discogs-EffNet<br/>→ 3,686-number embedding"]
    CLF["Classifier<br/>trained on my folders"]
    NEW["New track"]
    NAME["Opinion 1:<br/>name-based guess"]
    SOUND["Opinion 2:<br/>sound model"]
    AGREE{"Agree?"}
    MOVE["Move to genre +<br/>energy folder"]
    JSON["_app/inbox.json<br/>suggestion + how sure"]
    APP["Labeling app<br/>moves + logs"]

    LIB --> EMB --> CLF --> SOUND
    NEW --> NAME --> AGREE
    NEW --> SOUND --> AGREE
    AGREE -- yes --> MOVE --> LIB
    AGREE -- no --> JSON --> APP -- "I listen and label" --> LIB
    APP -. "my labels count 5x in training" .-> CLF
```

I have about 2,300 DJ tracks, sorted by ear into genre folders (House, Techno,
UK Garage, Downtempo, …). Most genres have energy subfolders, such as
`1 Warm-up`, `2 Driving` and `3 Piek & Hard`. New downloads pile up in an inbox,
and sorting them by hand is slow. The goal: a sorter that learns *my* taste from
the folders I already made, sorts the easy tracks by itself, and asks me about
the rest.

1. **Embeddings.** Pretrained audio models (musicnn and Essentia's
   Discogs-EffNet) turn each track into 3,686 numbers: a fingerprint of how it
   sounds. I don't train these models.
2. **Classifier (supervised learning).** A small scikit-learn model learns to
   map fingerprints to my folders. The labels are simply where I put each
   track.
3. **Two opinions per new track.** One guess from artist and title (Claude
   reads the file name), one from the sound model. If they roughly agree (the
   name guess is in the sound model's top 2, or gets at least 20%), the track
   is moved.
4. **Disagreement → the app's Inbox (active learning).** The tracks the system
   is unsure about are the ones worth my time. I label them in the app (human
   in the loop), and my labels feed back into training.

One label on a track the model is unsure about teaches it more than ten labels
on tracks it already gets right. So instead of checking the whole library, I
only listen to what the model asks about.

More detail:
[how it works and the app](docs/how-it-works.md) ·
[genre results and model check](docs/results.md) ·
[energy study](docs/energy-study.md) ·
[experiment log](docs/experiments.md) ·
[Spotify sync](docs/spotify.md)

## Try it without my library

The app is one HTML file. To try it with made-up data:

```bash
python -m http.server        # in the repo root
```

Then open `http://localhost:8000/app/index.html?selftest&demo` in Chrome or
Edge. It tests move + undo in the browser's private storage (it never touches
your real files), then loads the examples from `examples/` with generated
tones, so you can click through the views. Keys:
[docs/how-it-works.md](docs/how-it-works.md#keys).

**Hosting it on GitHub Pages** (not set up yet): in the repo's Settings →
Pages, choose "Deploy from a branch", branch `main`, folder `/ (root)`. The demo
would then be at
`https://vincentverwee.github.io/<repo-name>/app/index.html?selftest&demo`.
The demo loads `../examples/` over http(s), which Pages serves; it needs Chrome
or Edge (File System Access API).

## What I learned

- **Look at the data, not only the score.** The batch effect barely moved the
  accuracy (69.1% → 69.2%), so the number alone would never have shown it. The
  t-SNE map did: an island of 82 unrelated tracks was the clue.
- **When nothing beats the baseline, check the labels.** My energy features
  couldn't beat "always the most common level" because the labels came from a
  formula, not from my ear. Weighting my own labels did more (48% → 59%) than
  any feature I added.
- **Fix the test before you look.** A frozen test set and rules decided in
  advance kept me honest: the PCA 8 setting that won the cross-validation sweep
  (68%) lost on the test set (55% vs 60%), so I kept the current model.
- **Spend labels where the model is unsure.** The genre learning curve rises
  only slowly (+1.1% from 80% to 100% of the data), so more labels of the same
  kind help little. Targeted labels on doubtful tracks, and pair comparisons for
  energy, are where my listening time pays off.

## Spotify sync

`spotify/spotify_sync.py` mirrors every genre folder as a private Spotify
playlist, ordered by BPM. It scores each search result on artist, title, mix
name and duration, caches the matches, and lets me fix unsure ones with an
overrides file. The match rate per genre is still to be measured.
[Full description](docs/spotify.md).

## Limitations

- The party folders (Feest, Remixes, Meezingers) are partly a human concept:
  "when I play it", which sound alone cannot fully capture.
- Energy is more a sliding scale than three boxes; most energy errors are one
  level off.
- My own labels are noisy too: some choices are "vibe".
- Small classes (Leftfield 22 tracks, Acid 38) give unreliable per-class
  numbers.
- Everything is measured on one library.

## Built with

Python, scikit-learn, TensorFlow, librosa, Essentia models (Discogs-EffNet) and
musicnn for the sorter; vanilla JavaScript (Web Audio, File System Access API)
for the app. Designed by me, built with AI coding assistants (Claude Code /
Claude).

## Repo layout

| Path | What it is |
|---|---|
| `app/index.html` | The labeling app: one file, no install |
| `sorter/` | Snapshot of the live sorter scripts (`sorteer.py` and helpers; `sorteer-oud.py` is the first version) |
| `sorter/portfolio/` | Figures, the model check, the energy tests and the energy feature study |
| `spotify/` | Spotify sync: library folders as private playlists |
| `docs/` | How it works, results, energy study, Spotify sync, experiment log, figures |
| `examples/` | Made-up `bibliotheek.json` and `inbox.json` (the app's input) |
| `sync-sorter.ps1` | Copies a snapshot of the live sorter and figures into this repo |

The live sorter lives on my USB library and is edited there; this repo holds a
snapshot. Fingerprints, models and my track lists are not in the repo.

## Setup

The sorter runs in **WSL (Ubuntu 22.04)**, not in Windows Python:
`essentia-tensorflow` has no Windows build, and the stored fingerprints and
labels use Linux-style `/` paths. Ubuntu 22.04 ships Python 3.10, the version
the sorter was built on (TF 2.15 needs numpy < 2).

1. Once, in an admin PowerShell: `wsl --install -d Ubuntu-22.04`, then reboot.
2. Double-click `setup-wsl.bat` in the sorter folder. It installs ffmpeg and a
   venv in `~/djsorter` with the pinned versions from `requirements.txt`
   (`musicnn` with `--no-deps`).
3. Double-click `run-maak.bat` to write the app data, or `run-analyse.bat` to
   analyse the inbox (it repeats until `KLAAR`). Both only analyse; neither
   moves music.

`bash wsl-run.sh check` re-fingerprints 3 tracks and compares them with the
stored ones, to make sure a new environment produces the same kind of
fingerprint.

> **Keep the three Discogs model files** in `fingerprints/`
> (`discogs-effnet-bs64-1.pb`, `genre_discogs400-discogs-effnet-1.pb` and
> `.json`). Never move, rename or delete them: every fingerprint depends on
> them and they may not be downloadable again.

## Run it yourself

**The app:** open `app/index.html` in Chrome or Edge and pick your library root
(read/write). It needs `_app/bibliotheek.json` and `_app/inbox.json` from the
sorter (format and made-up examples:
[docs/how-it-works.md](docs/how-it-works.md#data-contract), `examples/`). To
try it without a library, see [Try it without my library](#try-it-without-my-library).

**The sorter** expects to sit two folders below your library root
(`<library>/<any folder>/<sorter folder>/sorteer.py`), with numbered genre
folders in the root (`02 House`, `03 Techno/2 Driving`, …). It needs the
environment from [Setup](#setup) (plus `matplotlib` for the portfolio figures),
and these Essentia models in a `fingerprints/` folder next to the script:

- https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
- https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb
- https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json

| Command | What it does |
|---|---|
| `python sorteer.py mappen` | show the genre codes read from disk |
| `python sorteer.py leer` | fingerprint the library (repeat until KLAAR) |
| `python sorteer.py analyse` | fingerprint and judge the inbox (repeat until KLAAR) |
| `python sorteer.py runs` / `undo [run-id]` | list runs / put a run back |
| `python appdata.py maak [keuzes.csv]` | write the app data (`_app/bibliotheek.json`, `_app/inbox.json`) |

The older commands from before the app (`verplaats`, `ronde`, `kaart`, `luister`)
are gone: the app now does the moving and labeling. `sorteer-oud.py` keeps the first version.

## License

[MIT](LICENSE)

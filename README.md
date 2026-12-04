# DJ Library Sorter Model

A sorter that learns how I file my DJ library by ear, and only asks me about the tracks it
isn't sure of.

![Map of my DJ library](docs/img/library-map.png)

*1,625 tracks from my DJ library. Each dot is a track, placed by its 3,686-number audio
fingerprint (musicnn + Discogs-EffNet, projected to 2D with t-SNE) and coloured by the folder I
sorted it into.*

## The problem

I have about 1,600 DJ tracks, sorted by ear into genre folders (House, Techno, UK Garage,
Downtempo, …). Most genres have energy subfolders, such as `1 Warm-up`, `2 Driving` and
`3 Piek & Hard`. New downloads pile up in an inbox, and sorting them by hand is slow.

The goal: a sorter that learns *my* taste from the folders I already made, sorts the easy
tracks by itself, and asks me about the rest.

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

1. **Embeddings.** Pretrained audio models (musicnn and Essentia's Discogs-EffNet) turn each
   track into 3,686 numbers: a fingerprint of how it sounds. I don't train these models.
2. **Classifier (supervised learning).** A small scikit-learn model learns to map fingerprints
   to my folders. The labels are simply where I put each track.
3. **Two opinions per new track.** One guess from artist and title (Claude reads the file
   name), one from the sound model. If they roughly agree (the name guess is in the sound
   model's top 2, or gets at least 20%), the track is moved.
4. **Disagreement → the app's Inbox (active learning).** The tracks the system is unsure about
   are the ones worth my time. I label them in the app (human in the loop), and my labels
   feed back into training.

One label on a track the model is unsure about teaches it more than ten labels on tracks it
already gets right. So instead of checking the whole library, I only listen to what the model
asks about.

Details: [docs/how-it-works.md](docs/how-it-works.md).

## Results

**Genre accuracy: 70.2%**, 5-fold cross-validation, 1,625 tracks. DJ sets are left out,
because that folder is sorted by length, not by sound.

![Genre confusion matrix](docs/img/confusion-matrix.png)

| | musicnn | + Discogs-EffNet |
|---|---|---|
| Genre accuracy | 62% | 67.6% |
| Accuracy, most confident 30% | 91% | 95% |
| Auto-accepted when my label is right | 79% | 83% |

It went from 69.1% (after the first 60 labels) to 69.2% (batch effect fixed) to 70.2% (after
six genre rounds).

Strongest genres: Reggae & Dub 97%, Downtempo 90%, Techno 84%, 90s Rave 81%. Hardgroove has
only 12 tracks, too few to judge.

All tables: [docs/results.md](docs/results.md). What I tried, in order:
[docs/experiments.md](docs/experiments.md).

### Reading the map

t-SNE keeps neighbours together; the axes and the distances between far-apart clusters mean
nothing.

- Techno is on top, with Acid and Hardgroove mixed in: the model hears acid as techno with a
  303 line (Acid → Techno 56%).
- The party zone (Eurodance, Remixes, Feest) overlaps, because those folders are about the
  moment in the night, not only about sound.
- Trance flows into 90s Rave. UK Garage and Bassline share a cluster. House is the band in the
  middle, and the sing-alongs cluster as "songs".
- Downtempo sits with Leftfield and calm Drum & Bass (D&B → Downtempo 30%).
- Reggae & Dub is completely separate.

## Story: debugging a batch effect

The map showed an island of 82 tracks from every genre, far from everything else. They didn't
sound alike, so something else connected them. File format, sample rate and length were
normal; only the musicnn part of their fingerprints differed. Re-fingerprinting gave
identical vectors for normal tracks (cosine similarity 1.000) and slightly different ones for
the island (0.998): those tracks had been fingerprinted earlier with slightly different
processing.

![Batch effect before and after](docs/img/batch-effect.png)

After re-fingerprinting the 82 tracks, the fake cluster disappeared and they moved back among
their own genres. Genre accuracy barely changed (69.1% → 69.2%): the artifact distorted the
map more than the classifier. The small clump left over is real: DJ Shadow alternate takes of
the same songs.

## Story: energy levels and label leakage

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
ear. So I let the model learn from my own labels (each one left out and predicted):

| Training labels | Matches my choice |
|---|---|
| Formula labels only | 48% |
| My labels count normally | 55% |
| My labels count 5x | 59% |
| Only my labels, where there are enough | 64% (50 measurable) |

Now built in: my labels count 5x, and from 20 own labels in a genre, energy for that genre
learns only from me. With only 69 test tracks, these numbers are indicative.

## Testing my own hypothesis

I hear trance as more energetic than its average suggests: long breakdowns, then a big drop.
So I fingerprinted the 3 most intense 15 s sections of each track and added structure
features (breakdown share, drop/break contrast, number and length of breaks). Tested on 231 of
my own energy labels from genre rounds, leave-one-out per genre:

| Fingerprint | Matches my energy choice |
|---|---|
| Normal fingerprint | 53.2% |
| Drops only | 51.5% |
| Normal + drops | 52.8% |
| Normal + structure | 54.1% |

All within noise, so not adopted. The surprise: the structure measure said eurodance has
*more* breaks than trance (24% vs 11% of the track), the opposite of what you hear. It used
loudness, but a trance breakdown isn't quieter; only the kick drops out. Next attempt: detect
breaks via the kick. Details: [docs/experiments.md](docs/experiments.md).

## Workflow now: the app

The loop: my Claude session runs the sorter, which only *analyses* and writes
`_app/bibliotheek.json` and `_app/inbox.json`. I label in the app, which moves the files itself:
every move goes to `_verplaatslog.csv` (the same log the sorter's `undo` reads), and every
decision goes to `menselijke_labels.csv`. The next run retrains on those labels (5x weight) and
writes new JSON.

The app has three views:

- **Explorer**: a map of the whole library with filters, neighbours and crates (set lists,
  exported as M3U8 for Rekordbox).
- **Trainer**: rounds of 40 per genre: 20 tracks the model doubts most (spread over the energy
  levels), 10 from other genres it links to this one, and 10 random. That's classic active
  learning: uncertainty sampling plus boundary candidates plus a random control.
- **Inbox**: new music, least sure first; Enter accepts the suggestion (with a cleaned file
  name), duplicates get flagged.

Decisions are marks until I press **Verplaats**. **Undo last batch** puts a batch back. The
app never erases audio: DEL moves a file to `_Verwijderen (mag weg)`.

Earlier genre rounds (copies in `_Luisteren`, answers processed by the sorter): 
Techno, House, Trance, Feest, Meezingers and Remixes, 40 tracks each: about 240
own labels in total.

## Limitations

- The party folders (Feest, Remixes, Meezingers) are partly a human concept: "when I play it",
  which sound alone cannot fully capture.
- Energy is more a sliding scale than three boxes; most energy errors are one level off.
- My own labels are noisy too: some choices are "vibe".
- Small classes (Hardgroove 12 tracks, Leftfield 23) give unreliable per-class numbers.
- Everything is measured on one library.

## What I learned

<!-- TODO (Vincent): write these in your own words. Some starting points: -->
- TODO: a map of the data (t-SNE) found a bug that the accuracy number hid.
- TODO: when a model can't beat the baseline, check the labels before adding features.
- TODO: an honest test set (only my own choices) changed the conclusion completely.
- TODO: active learning: a few labels on uncertain tracks beat many labels on easy ones.

## Built with

Python, scikit-learn, TensorFlow, librosa, Essentia models (Discogs-EffNet) and musicnn for the
sorter; vanilla JavaScript (Web Audio, File System Access API) for the app. Designed by me,
built with AI coding assistants (Claude Code / Claude).

## Repo layout

| Path | What it is |
|---|---|
| `app/index.html` | The labeling app: one file, no install |
| `sorter/` | Snapshot of the live sorter scripts (`sorteer.py` and helpers; `sorteer-oud.py` is the first version) |
| `sorter/portfolio/` | Scripts that make the figures and the energy test |
| `docs/` | How it works, results, experiment log, figures |
| `examples/` | Made-up `bibliotheek.json` and `inbox.json` (the app's input) |
| `sync-sorter.ps1` | Copies a snapshot of the live sorter and figures into this repo |

The live sorter lives on my USB library and is edited there; this repo holds a snapshot.
Fingerprints, models and my track lists are not in the repo.

## Run it yourself

**The app:** open `app/index.html` in Chrome or Edge and pick your library root (read/write).
It needs `_app/bibliotheek.json` and `_app/inbox.json` from the sorter (format and made-up
examples: [docs/how-it-works.md](docs/how-it-works.md#data-contract), `examples/`). To try it
without a library, run `python -m http.server` in the repo and open
`http://localhost:8000/app/index.html?selftest&demo`: it tests move + undo in the browser's
private storage, then loads the examples with generated tones. Keys:
[docs/how-it-works.md](docs/how-it-works.md#keys).

**The sorter** expects to sit two folders below your library root
(`<library>/<any folder>/<sorter folder>/sorteer.py`), with numbered genre folders in the root
(`02 House`, `03 Techno/2 Driving`, …). It needs Python with `essentia-tensorflow`, `musicnn`,
`scikit-learn`, `librosa` and `matplotlib`, plus these Essentia models in a `fingerprints/`
folder next to the script:

- https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
- https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb
- https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json

| Command | What it does |
|---|---|
| `python sorteer.py mappen` | show the genre codes read from disk |
| `python sorteer.py leer` | fingerprint the library (repeat until KLAAR) |
| `python sorteer.py analyse` | fingerprint and judge the inbox (repeat until KLAAR) |
| `python sorteer.py verplaats keuzes.csv [--proef]` | move tracks; `--proef` only shows what would happen |
| `python sorteer.py ronde <genre> [n]` | genre round: ~n copies of one genre to `_Luisteren` |
| `python sorteer.py kaart` | write `_Luisteren/_kaart.json` for the app's map panel |
| `python sorteer.py luister [--proef]` | process the app's answers |
| `python sorteer.py runs` / `undo [run-id]` | list runs / put a run back |

The scripts and their comments are in Dutch.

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
  are noisy (see [energy-study.md](energy-study.md#energy-levels-and-label-leakage)).

## Decision rule for a new track

1. **Opinion 1, name-based:** Claude reads artist and title and picks a genre.
2. **Opinion 2, sound:** the genre model gives a probability for every genre.
3. If opinion 1 is among the sound model's **top 2**, or gets **at least 20%**, the track is
   moved. The energy model picks the energy folder.
4. Otherwise the track stays in `00 Inbox`; its suggestion and how sure it is go into
   `_app/inbox.json`, and I decide in the labeling app.

The classifier is not saved: it retrains from the folders on every run. So when I move a track
myself, the next run learns from it.

Every move is written to a log (`run;tijd;oud pad;nieuw pad;reden`), and `undo` puts a whole
run back.

## The loop

```
sorter (Claude session) writes _app/bibliotheek.json + _app/inbox.json   (analysis only, never moves)
  → I label in the app (Explorer / Trainer / Inbox): decisions are marks
  → "Verplaats N tracks": the app moves the files, logs every move, adds my labels to menselijke_labels.csv
  → next sorter run retrains (my labels weigh 5x) and writes new JSON
```

## Workflow in short

The loop: my Claude session runs the sorter, which only *analyses* and writes
`_app/bibliotheek.json` and `_app/inbox.json`. I label in the app, which moves
the files itself: every move goes to `_verplaatslog.csv` (the same log the
sorter's `undo` reads), and every decision goes to `menselijke_labels.csv`. The
next run retrains on those labels (5x weight) and writes new JSON.

The app has three views:

- **Explorer**: a map of the whole library with filters, neighbours and crates
  (set lists, exported as M3U8 for Rekordbox).
- **Trainer**: rounds of 40 per genre: 20 tracks the model doubts most (spread
  over the energy levels), 10 from other genres it links to this one, and 10
  random. That's classic active learning: uncertainty sampling plus boundary
  candidates plus a random control.
- **Inbox**: new music, least sure first; Enter accepts the suggestion (with a
  cleaned file name), duplicates get flagged.

Decisions are marks until I press **Verplaats**. **Undo last batch** puts a
batch back. The app never erases audio: DEL moves a file to `_Verwijderen (mag
weg)`.

Earlier genre rounds (copies in `_Luisteren`, answers processed by the sorter):
Techno, House, Trance, Feest, Meezingers and Remixes, 40 tracks each: about 240
own labels in total.

## The labeling app (`app/index.html`)

One HTML file for Chrome or Edge: File System Access API, Web Audio, no server, no install.
Pick the library root once (**Library root…**, read/write). The app remembers it (IndexedDB)
and shows **Reopen …** when Chrome wants the permission confirmed again.

It reads audio anywhere under the root and only changes files when I press **Verplaats**:

- it moves (or renames) audio files. It deletes an original only as the last step of a
  verified copy, when `move()` isn't available. DEL moves a file to `_Verwijderen (mag weg)`;
  nothing is erased.
- it appends to `_verplaatslog.csv` and `_Niet-muziek/_sorteer-tool/menselijke_labels.csv`.
  Old rows are never rewritten.

**Refresh** (button, R or F5, and when the tab gets focus) reloads the JSON. The JSON is only as
new as the last sorter run, so the app replays its own logged moves since `gemaakt` on top of it.
A missing or half-written file gives a friendly message in the view that needs it.

### Three views

- **Explorer** (set preparation): a zoomable t-SNE map of the whole library, coloured by genre
  or by energy, with an option to show only my own labels. Filters: genres, level, BPM range,
  text; filtered-out dots fade. There is a sortable list of the visible tracks. A click plays the
  track and shows its details: model bars and the 5 nearest neighbours, also drawn as lines on
  the map. **Crates** (named set lists, kept in localStorage): drag to reorder, total length,
  export M3U8 (paths relative to the root, so save it in the root and Rekordbox imports it as a
  playlist) or CSV. Relabeling from here gets `bron` explorer.
- **Trainer** (improve the model): one card per genre with its track count, how many I labeled
  myself, and the average doubt. A click starts a round of 40, skipping my own labels and marked
  tracks:
  - 20 **energy doubt**: the highest `twijfel` in this genre, taken in turn from each energy
    level;
  - 10 **might belong here**: tracks from other genres that have this genre in their model top 2
    or at ≥ 20%;
  - 10 **random** from this genre, so the model doesn't only see hard cases.

  The 40 are shuffled, and each track shows which group it came from. This is classic active
  learning: uncertainty sampling, plus candidates near the class boundary, plus a random
  control. The energy buttons are big; at the end a summary shows kept / moved level / moved
  genre.
- **Inbox** (new music): sorted least sure first, with a bar for how sure the suggestion is.
  Enter or M accepts `voorstel`. A duplicate (`dubbel_van`) gets a red badge, the path of the
  library copy (playable), and DEL is suggested; the decision stays mine. A mini-map shows where
  the track lands among the library. Tracks I don't answer: the model decides at the next
  sorting run if it's sure enough; otherwise they stay in the inbox.

### Labeling panel (the same in every view)

Genre tiles per top folder in the genre colours, with drill-down to subfolders (01 → Feest /
Meezingers / Remixes) and energy. White outline = folder now, blue dot = suggestion (model top
genre + level; Inbox: `voorstel`), green = marked. Plus **X** (decide later, removes the mark)
and **DEL**. A decision only **marks** the track (✓ everywhere). The orange bar shows
"N tracks marked – Verplaats N tracks"; marks survive a reload (localStorage).

### Moving

Target = `genres[code].pad` + the `niveaus` entry starting with the chosen digit (genres
without levels: `pad`); DEL → `_Verwijderen (mag weg)`. For each marked track:

- same folder and name → no move, but it still counts as a confirmation (human label);
- otherwise `move()` (or copy → size check → remove original). A name collision gets ` (2)`,
  ` (3)`. Inbox tracks get `voorstel.bestandsnaam` as their new name, in the same log row;
- a locked file (open in Rekordbox) is skipped and reported, and the batch continues;
- each move is appended to `_verplaatslog.csv` right away:
  `run;tijd;oud pad;nieuw pad;reden`, with `run` = `app-YYYYMMDD-HHMMSS` and `reden` like
  `app inbox: 09 niveau 2 (M) + hernoemd`;
- every decided track (moved or confirmed; not X, not DEL) goes to `menselijke_labels.csv`
  (`pad;bron;datum`, new path, `bron` = `app-inbox` / `app-trainer` / `app-explorer`, + ` M`
  for the M key) unless it's already listed.

Afterwards: a summary (moved / confirmed / skipped) and "Rekordbox: run Relocate for moved
tracks".

**Undo last batch** (click twice) moves the last `app-…` run back, newest first, and appends
`undo-app-…` rows. The sorter's `undo` reads the same log, but **always give it a run id**:
without one it takes the newest run, which after an app undo is that `undo-app-…` run.

### Keys

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | back / forward 10 s |
| ↑ / ↓ | forward / back 25% |
| K | skim: 8 s each at 20, 40, 60 and 80% |
| Enter | keep the current folder (Inbox: accept the suggestion) |
| M | take the suggestion |
| 1 / 2 / 3 | energy for the open genre (Trainer: the round's genre) |
| G or / | genre search (aliases such as `dnb`, `ukg`, `hg`, `90s` are in `ALIASES` at the top of the script) |
| X | decide later (removes the mark) |
| V / Del | DEL |
| S | skip (Trainer / Inbox) |
| Esc | close the drill-down |
| R / F5 | refresh |
| ? | hide / show the key list |

Playback starts at the drop: the first part after 15% that is nearly as loud as the loudest
part, or 30% if there is none.

### Data contract

Made-up examples: [`examples/bibliotheek.json`](../examples/bibliotheek.json),
[`examples/inbox.json`](../examples/inbox.json).

`_app/bibliotheek.json`: `gemaakt`, `genres` (`code → {pad, niveaus}`), and `tracks` with `id`,
`pad` (relative to the root, `/`), `naam`, `genre`, `niveau`, `x`/`y` (t-SNE, 0-100), `bpm`,
`duur` (minutes), `eigen` (I labeled it), `model_genre` / `model_niveau` (`[code, p]` lists),
`twijfel` (0 = sure, 1 = unsure), and `buren` (ids of the 5 most similar tracks).

`_app/inbox.json`: `gemaakt`, and `tracks` with the same fields plus `voorstel`
(`genre`, `niveau`, `zeker`, `bestandsnaam`) and an optional `dubbel_van` (library path of
the same track).

CSV files use `;` and UTF-8 with BOM, so Excel opens them.

### Testing

`app/index.html?selftest` (served over http, e.g. `python -m http.server`) builds a throwaway
library in the browser's private storage (OPFS). It moves, renames, handles collisions, logs,
writes labels and undoes, once with `move()` and once with the copy fallback, and reports
`SELFTEST OK`. `?selftest&demo` then loads the example JSON with generated tones, to click
through the views. The pure parts (CSV, round sampling, drop finder) have `console.assert`
checks that run on every load.

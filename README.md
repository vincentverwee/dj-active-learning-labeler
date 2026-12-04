# dj-active-labeler

A human-in-the-loop labeling tool for an active learning setup that sorts my DJ library.

This repo is only the labeling part: one `index.html` that plays tracks and lets me
label them fast with the keyboard. The rest of the loop (embeddings, classifier,
sorter) lives in separate scripts.

## The system around this app

```mermaid
flowchart LR
    LIB["Library folders<br/>genre folder = genre label<br/>1/2/3 subfolder = energy label"]
    EMB["Pretrained audio models<br/>musicnn + Essentia Discogs-EffNet<br/>→ embedding per track"]
    CLF["Classifier<br/>scikit-learn"]
    SORTER["Sorter<br/>sorts new tracks"]
    INBOX["00 Inbox\_Luisteren<br/>N.. tracks it wasn't sure about<br/>T.. training copies"]
    APP["dj-active-labeler<br/>(this app)"]
    CSV["training_antwoorden.csv"]
    DESK["Claude Desktop<br/>'verwerk de antwoorden'"]

    LIB --> EMB --> CLF --> SORTER
    SORTER -- "active learning: uncertain tracks" --> INBOX
    INBOX --> APP -- "I listen and label" --> CSV
    CSV --> DESK -- "moves tracks, deletes copies" --> LIB
    LIB -. "retrain on corrected folders" .-> CLF
```

1. **Embeddings.** Pretrained audio models (musicnn and Essentia Discogs-EffNet) turn each
   track into an embedding: a list of numbers that works as a fingerprint of how it sounds.
2. **Classifier.** A small scikit-learn classifier is trained on those embeddings. The labels
   come from my library folders: the genre folder is the genre label, the energy subfolder is
   the energy label (1 low / 2 mid / 3 peak). That is supervised learning.
3. **Active learning.** The sorter puts everything it wants me to check in one folder,
   `00 Inbox\_Luisteren`: `N01 …` are new tracks it wasn't sure about, `T01 …` (or `G`/`E`)
   are training copies of library tracks the model is least certain about. `_training.csv`
   lists the current folder ("now"), the model's guess ("model") and why it asks ("reden").
4. **This app.** I listen and label those tracks with the keyboard. Answers go to
   `training_antwoorden.csv` in `_Luisteren`.
5. **Back into the library.** I tell my Claude Desktop session "verwerk de antwoorden". It
   moves the tracks to the folders I picked, deletes the training copies and removes the
   answered rows from `_training.csv`. The classifier retrains on the corrected folders, and
   the loop repeats.

## Why this setup

One label on a track the model is unsure about teaches it more than ten labels on tracks it
already gets right. So instead of labeling the whole library, I only label what the model
asks about. Weak classes with few examples, like Hardgroove and Acid, improve fastest when
they get more labels.

## Quick start

1. Double-click `index.html`. It opens in Chrome or Edge (Firefox and Safari lack the
   File System Access API). No install, no server.
2. Click **Open folder…** and pick either:
   - the library root (`C:\Users\vince\Music\USB`): the app finds `00 Inbox\_Luisteren`
     itself and reads the genre list from the numbered library folders, or
   - the `_Luisteren` folder. Then use **Library…** to load the genre list, or it falls back
     to the genres named in `_training.csv`.
3. Chrome asks for permission to edit the folder: allow it (needed to write the CSV).
4. The app starts at the first unanswered track (by code: `N01`, `N02` … `T01`) and plays it
   from the drop: the first part after 15% that is nearly as loud as the loudest part (30% if
   there is no clear one). Label, press Enter, and it moves to the next unanswered track.

### The screen

- **Left:** all tracks, with **Open** on top and **Done** below. Dot colors: grey = open,
  green = answered, amber = X, red = V. Click a track to jump to it. Hover to see its answer.
- **Waveform:** colored like rekordbox: red = bass, green = mids, blue = highs. A kick-heavy
  techno track and a vocal pop track look different at a glance. The part after the playhead
  is dimmed, and the faint lines mark 25/50/75%. Hover for the time, click to jump. The next
  track's waveform is prepared in the background.
- **Energy:** when the library is loaded, the app reads each genre's real energy folders and
  shows their names (`2 Dansen`, `3 Club & Piek`). For a genre with energy folders, Enter
  waits until you press 1/2/3. For a genre without them (04 Hardgroove), the energy is
  cleared. The CSV still stores `1`/`2`/`3`.
- **Going back:** a track you return to continues where you left it.

The app remembers the folder. Next time it opens it by itself, or shows a **Reopen …** button
when Chrome wants the permission confirmed again.

Answers are saved after every track. **Refresh** (or F5 / R, and automatically when the tab
gets focus again) rescans `_Luisteren` and re-reads `_training.csv`: new tracks appear, tracks
that are gone disappear, saved answers stay. Once Claude Desktop has processed the answers and
the answers file is gone, the app starts fresh. **Download CSV** gives a copy.

### Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | back / forward 10 s |
| ↑ / ↓ | forward / back 25% |
| K | skim: 8 s each at 20, 40, 60 and 80% (K again stops) |
| Enter | save the answer shown (starts as "now") and go to the next unanswered track |
| M | take the model's suggestion, save, next (asks for 1/2/3 if the model gave no energy) |
| G or / | genre search: type to filter, ↑↓, Enter, Esc |
| 1 / 2 / 3 | energy (the folder names are shown under the answer) |
| N | note (Enter or Esc returns to the keys) |
| Backspace | back to the track you were on before (works across refreshes) |
| S | skip to the next unanswered track without saving |
| X | not sure: saves genre `X`, Claude Desktop leaves it for later |
| V | verwijderen: saves genre `V` (wrong download or junk), Claude Desktop removes it |
| R / F5 | refresh (Ctrl+F5 still reloads the page) |
| ? | hide / show the key list |

Genre search matches the folder code or the start of a name: `03` → Techno, `07b` →
Bassline, `feest`, `meez`, `remix` → the subfolders of 01 Feest & Populair.
Short aliases (`dnb`, `ukg`, `hg`, `bl`, `90s`, `chill`, …) are in the `ALIASES` object at the
top of the script in `index.html`; edit it to add your own (alias → folder code).

### CSV files

Both use `;` as separator.

Input `_training.csv` in `_Luisteren`, written by the sorter (UTF-8 with BOM):

```
code;bestand;nu_genre;nu_energie;model_genre;model_energie;origineel;reden
```

`bestand` is relative to `_Luisteren`. `reden` shows as a grey hint under the file name.
`origineel` is for the sorter; the app ignores it. Empty columns show as `-`.

Output `training_antwoorden.csv`, written in the same folder, UTF-8 with BOM so Excel opens it:

```
code;bestand;genre;energie;opmerking;tijd
N01;N01 Artist - Title.mp3;04 Hardgroove;3;;2026-12-04 21:15:02
```

- `genre` is the library folder name; for a subfolder it is `01 Feest & Populair/Feest`.
- `genre` is `X` for "not sure, later" and `V` for "verwijderen" (wrong download or junk).
- `energie` is `1`, `2`, `3` or empty (for genres without energy subfolders).
- `code` is taken from the start of the file name (`N01`, `T01`).

## Safety

The app never moves, renames or deletes audio files. It only reads audio and writes one
file: `training_antwoorden.csv`. Moving tracks and deleting training copies is done by Claude
Desktop when I say "verwerk de antwoorden".

## Known limits

- AIFF does not play in Chrome/Edge; the app shows a message for those tracks.

## Terms

- **Embedding**: a list of numbers a pretrained model computes from audio; similar-sounding
  tracks get similar numbers.
- **Label**: the correct answer for one track (its genre and energy).
- **Classifier**: a model that maps an embedding to a label.
- **Supervised learning**: training a model on examples that already have labels.
- **Active learning**: the model chooses which unlabeled examples a human should label next,
  usually the ones it is least certain about.
- **Human-in-the-loop**: a person checks or corrects the model's output, and those
  corrections feed back into training.

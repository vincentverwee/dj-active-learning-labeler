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
    INBOX["00 Inbox\_Training<br/>copies of the least certain tracks"]
    APP["dj-active-labeler<br/>(this app)"]
    CSV["training_antwoorden.csv"]
    SORT["Sorter script<br/>moves originals, writes undo log"]

    LIB --> EMB --> CLF
    CLF -- "active learning: pick uncertain tracks" --> INBOX
    INBOX --> APP -- "I listen and label" --> CSV
    CSV --> SORT --> LIB
    LIB -. "retrain on corrected folders" .-> CLF
```

1. **Embeddings.** Pretrained audio models (musicnn and Essentia Discogs-EffNet) turn each
   track into an embedding: a list of numbers that works as a fingerprint of how it sounds.
2. **Classifier.** A small scikit-learn classifier is trained on those embeddings. The labels
   come from my library folders: the genre folder is the genre label, the energy subfolder is
   the energy label (1 low / 2 mid / 3 peak). That is supervised learning.
3. **Active learning.** The model picks the tracks it is least certain about and copies them to
   `00 Inbox\_Training` (`Genre\G01 …`, `Energie\E01 …`), with an optional `_training.csv`
   listing the current folder ("now") and the model's guess ("model").
4. **This app.** I listen and label those tracks with the keyboard. Answers go to
   `training_antwoorden.csv`.
5. **Back into the library.** My answers become new labels. The sorter script moves the
   originals (with an undo log), the classifier retrains on the corrected folders, and the
   loop repeats.

## Why this setup

One label on a track the model is unsure about teaches it more than ten labels on tracks it
already gets right. So instead of labeling the whole library, I only label what the model
asks about. Weak classes with few examples, like Hardgroove and Acid, improve fastest when
they get more labels.

## Quick start

1. Double-click `index.html`. It opens in Chrome or Edge (Firefox and Safari lack the
   File System Access API). No install, no server.
2. Click **Open folder…** and pick either:
   - the library root (`C:\Users\vince\Music\USB`): the app finds `00 Inbox\_Training`
     itself and reads the genre list from the numbered library folders, or
   - the `_Training` folder (or any folder with audio). Then use **Library…** to load the
     genre list, or it falls back to the genres named in `_training.csv`.
3. Chrome asks for permission to edit the folder: allow it (needed to write the CSV).
4. The first unanswered track starts playing at 30% of its length. Label, press Enter, next.

Answers are saved after every track. Close the tab whenever; reopening the folder continues
at the first unanswered track. **Download CSV** gives a copy.

### Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| ← / → | back / forward 10 s |
| ↑ / ↓ | forward / back 25% |
| Enter | save the answer shown (starts as "now") and go to the next track |
| M | take the model's suggestion, save, next |
| G or / | genre search: type to filter, ↑↓, Enter, Esc |
| 1 / 2 / 3 | energy low / mid / peak |
| N | note (Enter or Esc returns to the keys) |
| Backspace | previous track |
| S | skip without saving |

Genre search matches the folder code or the start of a name: `03` → Techno, `07b` →
Bassline, `feest`, `meez`, `remix` → the subfolders of 01 Feest & Populair.
Short aliases (`dnb`, `ukg`, `hg`, `bl`, `90s`, `chill`, …) are in the `ALIASES` object at the
top of the script in `index.html`; edit it to add your own (alias → folder code).

### CSV files

Both use `;` as separator.

Input (optional) `_training.csv` in the training folder:

```
code;bestand;nu_genre;nu_energie;model_genre;model_energie
```

Output `training_antwoorden.csv`, written in the same folder, UTF-8 with BOM so Excel opens it:

```
code;bestand;genre;energie;opmerking;tijd
G01;G01 Artist - Title.mp3;04 Hardgroove;3;;2026-12-04 21:15:02
```

- `genre` is the library folder name; for a subfolder it is `01 Feest & Populair/Feest`.
- `energie` is `1`, `2`, `3` or empty (for genres without energy subfolders).
- `code` is taken from the start of the file name (`G01`, `E12`).

## Safety

The app never moves, renames or deletes audio files. It only reads audio and writes one
file: `training_antwoorden.csv`. Moving files is the sorter script's job, and it keeps an
undo log.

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

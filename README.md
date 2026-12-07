# DJ Library Sorter Model

A sorter that learns how I file my DJ library by ear, and only asks me about the tracks it
isn't sure of.

![Labelled map of my DJ library](docs/img/library-map-labeled.png)

*1,676 tracks from my DJ library, placed by their audio fingerprint (musicnn + Discogs-EffNet,
t-SNE) and coloured by the folder I sorted them into. The labels explain why each cluster
forms.*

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

**Genre accuracy: 72.8%**, 5-fold cross-validation, 1,676 tracks. DJ sets are left out,
because that folder is sorted by length, not by sound. With folds grouped by song (no remix of
a song in both training and test) it is 71%; see the [model check](#model-check-overfitting-learning-curve-settings).

![Genre confusion matrix](docs/img/confusion-matrix.png)

| | musicnn | + Discogs-EffNet |
|---|---|---|
| Genre accuracy | 62% | 67.6% |
| Accuracy, most confident 30% | 91% | 95% |
| Auto-accepted when my label is right | 79% | 83% |

The library has since grown to 1,676 tracks, Hardgroove from 12 to 80: 72.8%.

Strongest genres: Reggae & Dub 99%, Downtempo 90%, Techno 84%, 90s Rave 83%, Meezingers 81%,
Hardgroove 78%.

Known confusions: Acid → Techno 47%, D&B → Downtempo 31%, UK Garage ↔ Bassline ~20%, Feest
and Remixes 31% (party folders = crowd moment, not one sound). Leftfield has only 22 tracks,
too few to judge.

What I tried, in order:
[docs/experiments.md](docs/experiments.md).

### Reading the map

t-SNE keeps neighbours together; the axes and the distances between far-apart clusters mean
nothing.

- Acid sits inside Techno (Acid → Techno 47%); Hardgroove (80 tracks) forms its own cluster
  next to it.
- The party folders (Eurodance, Remixes, Feest) overlap: they describe a moment in the night,
  not one sound.
- The tight trance group is modern uplifting Extended Mixes; older trance spreads through the
  middle towards 90s Rave.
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
their own genres; the labelled map at the top is the "after" picture. Genre accuracy barely
changed (69.1% → 69.2%): the artifact distorted the map more than the classifier. The small
clump left over is real: DJ Shadow alternate takes of the same songs.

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
loudness, but a trance breakdown isn't quieter; only the kick drops out. Retested with 484
labels in [Energy features](#energy-features-retested-with-484-labels); detecting breaks via the
kick is still open. Details: [docs/experiments.md](docs/experiments.md).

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

## Compare mode: energy by pairs

Picking a level 1/2/3 for one track is hard to do consistently: the answer depends on what I
just heard. Saying which of two tracks has more energy is easier and steadier. The Trainer's
**Compare** tile asks exactly that, for two tracks from the same genre folder ("which has more
percussion?" for Hardgroove). Both play from their loudest 15 seconds, so I never compare an
intro with a drop. The app finds that window itself (Web Audio: RMS per second, loudest 15 s,
cached). ↑ flips between A and B at the same spot after the drop. ← / → / ↓ answer A, B or
"about the same"; S skips. Nothing about the levels or the model shows until I've answered,
because a number on screen anchors the answer.

**Scores: Bradley-Terry.** Each answer is a game: the louder track wins, "same" is a draw (half
a win each). Per genre, a Bradley-Terry model turns the games into one score per track plus a
standard error. A weak Gaussian prior (SD 2 logits) centred on the old energy model's
out-of-fold guess keeps tracks with few comparisons sensible. With 3-5 comparisons, my answers
outweigh it. The same fit runs in the browser (live, after every click) and in Python
(`sorter/vergelijk.py`). Both are checked against one shared fixture.

**Picking pairs (active learning).** The next pair has two tracks whose scores are *close*
relative to their uncertainty: that's the pair whose answer I can't predict, so it teaches the
most. Coverage comes first: while any track in the genre has fewer than 3 comparisons, no track
gets a 6th. In every 5 pairs, 1 is random and looks just like the others. Only those random
pairs measure the model honestly. About 1 in 10 is a blind retest of a pair I answered at
least 3 days ago, which measures how consistent I am (the ceiling for any model).

**From scores to levels.** `appdata.py maak` refits the scores from `vergelijkingen.csv`
(append-only; paths follow moves through `_verplaatslog.csv`). Then, per genre, a regression
learns to predict the score from the audio fingerprint: scaler → PCA (≤12 components, since there
are only tens of compared tracks) → RidgeCV, with out-of-fold R² reported per genre. Its
target uses a neutral prior, so it learns from my answers and not from the old model. New inbox
tracks get a predicted score. Cut points on the score keep today's folder sizes. A genre only
switches to score-based levels after 100 comparisons and 40 tracks with 3 or more each,
only if the regression beats the mean (out-of-fold R² > 0), and only if it does no worse than
the old classifier on its test-set tracks. Nothing moves
automatically: **Apply levels** lists the tracks that would change level. Checked ones become
normal marks, so they're moved with Verplaats, logged and undoable.

**A fixed test set.** 60 of my own labels, spread over genre × level, were frozen in
`testset.csv` and are never trained on, not even by the genre model. Each maak reports the old
classifier vs the score-based levels on that set (exact and within one level), plus how often
each orders the random pairs the way I did.

| On the test set (60 tracks) | Exact level | Within one level (uninformative) |
| --- | --- | --- |
| Old energy classifier | 36/60 (60%) | 56/60 (93%) |
| Score-based levels | no comparisons yet | no comparisons yet |

Exact match is the metric that counts. Always guessing the most common level already gets 95%
within one level (see the model check below): most genres have only 2-3 levels, so a miss can
hardly be more than one level off, and that column can't separate good from bad.

## Model check: overfitting, learning curve, settings

`sorter/portfolio/model_check.py` checks both models without changing them (about 3 minutes in
WSL). The 60 test-set tracks are never used, not even to pick settings. Everything is 5-fold
cross-validation on the training data, **grouped by song**: versions and remixes of one song
(a song key from the title without remix/edit/bootleg parts) always land in the same fold.
Plain folds run alongside, and the difference is the "same song leak". Energy is trained the way
the model trains it, but scored only on my own labels (484 tracks).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/model-check/model-check-1-overfitting-dark.png"><img alt="Training vs out-of-fold accuracy for genre and energy" src="docs/img/model-check/model-check-1-overfitting-light.png" width="640"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/model-check/model-check-2-learning-curve-dark.png"><img alt="Learning curves for genre and energy" src="docs/img/model-check/model-check-2-learning-curve-light.png" width="760"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/model-check/model-check-3-settings-sweep-dark.png"><img alt="Out-of-fold accuracy for C and PCA settings" src="docs/img/model-check/model-check-3-settings-sweep-light.png" width="860"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/model-check/model-check-4-confusion-dark.png"><img alt="Genre confusion matrix" src="docs/img/model-check/model-check-4-confusion-light.png" width="640"></picture>

**Conclusions.**
- **Genre:** 71% out-of-fold against 88% on its own training data, so it overfits despite strong
  regularisation. The current setting (C 0.003, PCA 256) is still the best in the sweep, so this
  isn't a tuning problem.
- **Genre learning curve:** it's almost flat (+0.8% from 80% to 100% of the data). More folder
  labels of the same kind won't help much. What limits it are the boundaries the audio can't
  hear: Acid lands in Techno 58% of the time; Leftfield & Breaks splits over Rave classics and
  Downtempo; UK Garage and Bassline swap; Drum & Bass drifts to Downtempo; and the three 01 folders
  (Feest only 28% right) are a split by crowd, not by sound.
- **Energy:** the weak spot. 65% against 54% for always guessing the most common level, while
  my own labels are fitted almost perfectly (99%). The curve is still rising (+1.9%), which is
  what Compare mode is for.
- **Smaller energy setting:** PCA 8 scored 68% (+2.7%), but that's about 13 of 484 tracks and
  the best of 28 settings tried, so I haven't switched to it.
- **One-time test-set check:** to settle the PCA 8 question, I ran a single test with the rule
  fixed beforehand. Both energy models were trained exactly as the sorter trains them, scored
  once on the 60 test-set tracks, and PCA 8 would only replace PCA 32 if it got more levels
  exactly right. It didn't (see the table below), so the energy model stays at PCA 32. This was
  one decided-in-advance test, not tuning; no other setting has touched the test set
  (`sorter/portfolio/testset_energy.py`). PCA 8's cross-validation edge didn't hold up: picking
  the best of 28 is optimistic.
| Energy on the test set (60 tracks) | Exact level | Within one level (uninformative) |
| --- | --- | --- |
| Current model (PCA 32) | 36/60 (60%) | 56/60 (93%) |
| PCA 8 | 33/60 (55%) | 57/60 (95%) |
| Always the most common level | 23/60 (38%) | 57/60 (95%) |

- **Same song leak:** small (+0.7% genre, +1.4% energy), because only 88 songs have more than one
  version. The title-based key also joins a few different songs that share a title, which makes
  the grouped score a little stricter, not kinder.

## Energy features: retested with 484 labels

The earlier feature tests were small (69 and 231 own labels) and set up differently from the
live model. With 484 own energy labels I reran them under the model check rules: scored only on
my own labels, 5-fold cross-validation grouped by song, 5 repeats, exact level only. Every option
is compared with the current model on the same rows and the same folds, and only counts as
better if it is ahead on average **and** in at least 20 of the 25 folds
(`sorter/portfolio/energy_study.py`, about 3 minutes in WSL).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/model-check/energy-study-dark.png"><img alt="Exact energy accuracy per feature option vs the current model" src="docs/img/model-check/energy-study-light.png" width="860"></picture>

| Option | Exact level | vs current, same folds | Folds ahead |
|---|---|---|---|
| Always the most common level | 54.0% | | |
| **Current model** (fingerprint, PCA 32) | **63.9%** | | |
| 18 measured features alone | 62.2% | −1.7 pts | 9/25 |
| … trained on my labels only | 62.3% | −1.8 pts | 9/25 |
| Fingerprint + 18 features | 63.9% | 0.0 pts | 5/25 |
| … trained on my labels only | 64.2% | +0.2 pts | 12/25 |
| Fingerprint + drop fingerprint | 64.5% | +0.5 pts | 11/25 |
| Fingerprint + structure | 64.1% | 0.0 pts | 4/25 |

**Conclusions.**
- **Nothing beats the current model,** so nothing was adopted.
- **The 18 features now beat the baseline** (62% vs 54%; with 69 labels they didn't), but they
  stay below the fingerprint: they measure part of what it already hears.
- **Formula leakage checked.** The old energy folders came from a formula on these same features,
  so I also trained them on my own labels only. No change (62.2% vs 62.3%). Training the plain
  fingerprint model on my labels only gives the same +0.2 as adding the features to it.
- **Drop fingerprint:** helps in some genres and hurts in others (Feest 62% vs 56%, UK Garage 84%
  vs 77%, House 53% vs 60%). That's noise, not a pattern.
- **Caveat:** the added features share the current model's strong regularisation (C 0.003, fixed
  beforehand). For the 18 features and structure most folds came out tied: they hardly change a
  prediction. A looser setting might use them more, but choosing it after seeing these results
  would be tuning on the same folds.
- **Test set: not used.** The rule was fixed before any result: only the best option (drop
  fingerprint, 64.5%) gets one look at the 60 test-set tracks, testset look #2
  (`energy_study.py final`, which refuses to run twice). It hasn't been run yet, because
  kick-based break detection may join the options first.

## Spotify sync

`spotify/spotify_sync.py` mirrors every genre as one private Spotify playlist (`DJ · 01 Feest &
Populair`, `DJ · 03 Techno`, …), ordered by BPM. Sub-folders and energy
levels go together in their genre's playlist.
It only reads `_app/bibliotheek.json`; it never touches the audio files. `11 Sets & Mixes`,
`00 Inbox` and folders starting with `_` are skipped.

**Matching.** A file name `Artist - Title (Mix)` is parsed (both orders are tried, since some
names are `Title (Mix) - Artist`), then searched with Spotify's field filters
(`track:"…" artist:"…"`), with a plain query as fallback. Each candidate gets a score from 0 to 1:
artist similarity (35%), title similarity (35%), mix name (15%) and duration (15%: within 15 s is
good, more than 60 s off is bad).

| Score | Result |
|---|---|
| ≥ 0.85 | matched, added to the playlist |
| 0.60–0.85 | unsure: **not** added, listed in `onzeker.csv` |
| < 0.60 | not found, listed in `niet_op_spotify.csv` |

A name without " - " uses the artist and title from the file tags (`artiest`/`titel`). The rules
on top of the score:

- Same artist, title and version: matched, even if the length is off (my file may be a DJ edit
  with a longer intro).
- My file is an extended mix, edit or remix and Spotify only has the plain/radio cut: matched with
  the plain cut (right song). If Spotify has my exact version, that one wins.
- Spotify only has a *different* remix (my Gkat Remix, Spotify only the Tinlicker Remix): not found.
  A different remix is a different track.
- My file is plain and Spotify only has an extended or remix: unsure.
- No artist in the name or tags: matched only with an exact title and a length within 15 s,
  otherwise unsure.
- Cuts of the same recording count as "no mix name": `Original Mix`, `Orig. Mix`, `Radio Edit`,
  `Radio Mix`, `Single/Short/Main Version`, a bare `Edit`, `Clean`, `Explicit`, `(2011) Remaster(ed)`.

**Cache + overrides: the human in the loop.** Every result is cached in
`_app/spotify/matches.json`, so only new or renamed tracks are searched (a moved track keeps its
match). I check `onzeker.csv`, copy the good ones into `_app/spotify/overrides.csv` as `pad;uri`
(a Spotify track link works too) or `pad;SKIP`, and the next run takes those as given. It's the
same idea as the labeler: the machine does the bulk, I fix the cases it isn't sure about, and
those corrections stick.

**Run it.** One-time setup: create an app at developer.spotify.com, add the redirect URI
`http://127.0.0.1:8888/callback`, copy `spotify/.env.example` to `spotify/.env` with your client
ID, and `pip install -r spotify/requirements.txt`. The first run opens the browser to log in
(PKCE, no client secret).

The sync only sees `_app/bibliotheek.json`, and that file is only rewritten when my Claude
session runs "maak de app-data opnieuw". So the order is always: **sort** (app or sorter) →
**refresh the data** ("maak de app-data opnieuw") → **sync** (dry run, then `--apply`). Songs
deleted or moved on the USB leave their playlists on the next sync after a refresh.

| Command | What it does |
|---|---|
| `python spotify/spotify_sync.py` | dry run: matches, writes the reports, prints what would change on Spotify |
| `python spotify/spotify_sync.py --apply` | really creates/updates the playlists |
| `... --only 03` | one genre only |
| `... --apply --prune` | also deletes our playlists whose folder has no matched tracks left (without `--prune` they are emptied) |
| `... --max-searches 300` | tracks to search per run (default 300) |
| `... --force` | start even though `pauze.json` says Spotify still blocks us |

**Spotify's limits.** A development-mode app has no published request limit, and going over it
can get the app blocked for a whole day (my first run did about 200 searches a minute and got a
`Retry-After` of almost 24 hours). Calling again during a block can make it last longer. So the
script:

- makes at most one call per second, plus a little random jitter;
- searches at most 300 tracks per run and then stops cleanly; the next run continues from the
  cache. Playlists are synced on every run: a genre gets its playlist from its first match and
  fills up on later runs;
- only tries the plain-query fallback when the filtered search found nothing usable;
- handles a 429 itself: a short `Retry-After` (≤ 60 s) is waited out. A longer one saves the cache,
  writes the end of the block to `_app/spotify/pauze.json` and stops with "Spotify blocks us until
  …". Until that time the script refuses to start (unless `--force`).

The progress line shows `search 123/300 - matched 80, unsure 30, not found 13 - last save hh:mm`.
Matching the whole library (~1,700 tracks) takes a few runs spread over a day or two; after
that only new or renamed tracks are searched.

It only ever writes to playlists listed in `_app/spotify/playlists.json` whose name starts with
`DJ · `; a playlist is only rewritten when its content changed.

`matches.json`, `playlists.json` and the reports list my library, so they live in `_app/spotify/`
on the USB, not in this repo.

TODO (after the first run): match rate per genre.

| Genre | Matched | Unsure | Not found |
|---|---|---|---|
| TODO | | | |

## Limitations

- The party folders (Feest, Remixes, Meezingers) are partly a human concept: "when I play it",
  which sound alone cannot fully capture.
- Energy is more a sliding scale than three boxes; most energy errors are one level off.
- My own labels are noisy too: some choices are "vibe".
- Small classes (Leftfield 22 tracks, Acid 30) give unreliable per-class numbers.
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
| `sorter/portfolio/` | Figures, the model check, the energy tests and the energy feature study |
| `spotify/` | Spotify sync: library folders as private playlists |
| `docs/` | How it works, results, experiment log, figures |
| `examples/` | Made-up `bibliotheek.json` and `inbox.json` (the app's input) |
| `sync-sorter.ps1` | Copies a snapshot of the live sorter and figures into this repo |

The live sorter lives on my USB library and is edited there; this repo holds a snapshot.
Fingerprints, models and my track lists are not in the repo.

## Setup

The sorter runs in **WSL (Ubuntu 22.04)**, not in Windows Python: `essentia-tensorflow`
has no Windows build, and the stored fingerprints and labels use Linux-style `/` paths.
Ubuntu 22.04 ships Python 3.10, the version the sorter was built on (TF 2.15 needs numpy < 2).

1. Once, in an admin PowerShell: `wsl --install -d Ubuntu-22.04`, then reboot.
2. Double-click `setup-wsl.bat` in the sorter folder. It installs ffmpeg and a venv in
   `~/djsorter` with the pinned versions from `requirements.txt` (`musicnn` with `--no-deps`).
3. Double-click `run-maak.bat` to write the app data, or `run-analyse.bat` to analyse the
   inbox (it repeats until `KLAAR`). Both only analyse; neither moves music.

`bash wsl-run.sh check` re-fingerprints 3 tracks and compares them with the stored ones, to
make sure a new environment produces the same kind of fingerprint.

> **Keep the three Discogs model files** in `fingerprints/` (`discogs-effnet-bs64-1.pb`,
> `genre_discogs400-discogs-effnet-1.pb` and `.json`). Never move, rename or delete them: every
> fingerprint depends on them and they may not be downloadable again.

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
(`02 House`, `03 Techno/2 Driving`, …). It needs the environment from [Setup](#setup) (plus `matplotlib`
for the portfolio figures), and these Essentia models in a `fingerprints/`
folder next to the script:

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

Older commands from before the app (`verplaats`, `ronde`, `kaart`, `luister`) still exist, but
the app now does the moving and labeling.

The scripts and their comments are in Dutch.

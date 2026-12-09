# Spotify sync

Back to the [README](../README.md).


`spotify/spotify_sync.py` mirrors every genre as one private Spotify playlist
(`DJ · 01 Feest & Populair`, `DJ · 03 Techno`, …), ordered by BPM. Sub-folders
and energy levels go together in their genre's playlist. It only reads
`_app/bibliotheek.json`; it never touches the audio files. `11 Sets & Mixes`,
`00 Inbox` and folders starting with `_` are skipped.

**Matching.** A file name `Artist - Title (Mix)` is parsed (both orders are
tried, since some names are `Title (Mix) - Artist`), then searched with
Spotify's field filters (`track:"…" artist:"…"`), with a plain query as
fallback. Each candidate gets a score from 0 to 1: artist similarity (35%),
title similarity (35%), mix name (15%) and duration (15%: within 15 s is good,
more than 60 s off is bad).

| Score | Result |
|---|---|
| ≥ 0.85 | matched, added to the playlist |
| 0.60–0.85 | unsure: **not** added, listed in `onzeker.csv` |
| < 0.60 | not found, listed in `niet_op_spotify.csv` |

A name without " - " uses the artist and title from the file tags
(`artiest`/`titel`). The rules on top of the score:

- Same artist, title and version: matched, even if the length is off (my file
  may be a DJ edit with a longer intro).
- My file is an extended mix, edit or remix and Spotify only has the plain/radio
  cut: matched with the plain cut (right song). If Spotify has my exact version,
  that one wins.
- Spotify only has a *different* remix (my Gkat Remix, Spotify only the
  Tinlicker Remix): not found. A different remix is a different track.
- My file is plain and Spotify only has an extended or remix: unsure.
- No artist in the name or tags: matched only with an exact title and a length
  within 15 s, otherwise unsure.
- Cuts of the same recording count as "no mix name": `Original Mix`, `Orig.
  Mix`, `Radio Edit`, `Radio Mix`, `Single/Short/Main Version`, a bare `Edit`,
  `Clean`, `Explicit`, `(2011) Remaster(ed)`.

**Cache + overrides: the human in the loop.** Every result is cached in
`_app/spotify/matches.json`, so only new or renamed tracks are searched (a moved
track keeps its match). I check `onzeker.csv`, copy the good ones into
`_app/spotify/overrides.csv` as `pad;uri` (a Spotify track link works too) or
`pad;SKIP`, and the next run takes those as given. It's the same idea as the
labeler: the machine does the bulk, I fix the cases it isn't sure about, and
those corrections stick.

**Run it.** One-time setup: create an app at developer.spotify.com, add the
redirect URI `http://127.0.0.1:8888/callback`, copy `spotify/.env.example` to
`spotify/.env` with your client ID, and `pip install -r
spotify/requirements.txt`. The first run opens the browser to log in (PKCE, no
client secret).

The sync only sees `_app/bibliotheek.json`, and that file is only rewritten when
my Claude session runs "maak de app-data opnieuw". So the order is always:
**sort** (app or sorter) → **refresh the data** ("maak de app-data opnieuw") →
**sync** (dry run, then `--apply`). Songs deleted or moved on the USB leave
their playlists on the next sync after a refresh.

| Command | What it does |
|---|---|
| `python spotify/spotify_sync.py` | dry run: matches, writes the reports, prints what would change on Spotify |
| `python spotify/spotify_sync.py --apply` | really creates/updates the playlists |
| `... --only 03` | one genre only |
| `... --apply --prune` | also deletes our playlists whose folder has no matched tracks left (without `--prune` they are emptied) |
| `... --max-searches 300` | tracks to search per run (default 300) |
| `... --force` | start even though `pauze.json` says Spotify still blocks us |

**Spotify's limits.** A development-mode app has no published request limit, and
going over it can get the app blocked for a whole day (my first run did about
200 searches a minute and got a `Retry-After` of almost 24 hours). Calling again
during a block can make it last longer. So the script:

- makes at most one call per second, plus a little random jitter;
- searches at most 300 tracks per run and then stops cleanly; the next run
  continues from the cache. Playlists are synced on every run: a genre gets its
  playlist from its first match and fills up on later runs;
- only tries the plain-query fallback when the filtered search found nothing
  usable;
- handles a 429 itself: a short `Retry-After` (≤ 60 s) is waited out. A longer
  one saves the cache, writes the end of the block to `_app/spotify/pauze.json`
  and stops with "Spotify blocks us until …". Until that time the script refuses
  to start (unless `--force`).

The progress line shows `search 123/300 - matched 80, unsure 30, not found 13 -
last save hh:mm`. Matching the whole library (~1,700 tracks) takes a few runs
spread over a day or two; after that only new or renamed tracks are searched.

It only ever writes to playlists listed in `_app/spotify/playlists.json` whose
name starts with `DJ · `; a playlist is only rewritten when its content changed.

`matches.json`, `playlists.json` and the reports list my library, so they live
in `_app/spotify/` on the USB, not in this repo.


The match rate per genre is still to be measured (after the first full run).

"""Mirror the DJ library folders as private Spotify playlists. Never touches audio files.

Dry run by default (prints what would change); --apply writes to Spotify.
  python spotify/spotify_sync.py [--apply] [--prune] [--only 03] [--max-searches 300] [--force]
                                 [--lib path\\bibliotheek.json]
Searches at most --max-searches tracks per run, 1 call/s; a long 429 block stops the run and
is remembered in pauze.json. One playlist per genre, synced every run.
"""
import argparse, csv, difflib, json, os, random, re, sys, time, unicodedata

MATCH = 0.85      # score >= MATCH: added to playlists
UNSURE = 0.60     # UNSURE <= score < MATCH: onzeker.csv, not added; below: niet_op_spotify.csv
DUR_GOOD = 15     # seconds off that still counts as the same recording
DUR_BAD = 60      # seconds off that is surely another version
MIN_GAP = 1.0     # seconds between Spotify calls (development mode has no published limit)
JITTER = 0.3      # random extra seconds per call
MAX_WAIT = 60     # a longer Retry-After = blocked: save, write pauze.json, stop
BLOCK_GUESS = 3600  # seconds to stay away when Spotify gives no usable Retry-After
MAX_SEARCHES = 300  # tracks searched per run (--max-searches); the next run continues
LIB = r'C:\Users\vince\Music\USB\_app\bibliotheek.json'
PREFIX = 'DJ · '
SKIP_DIRS = ('11 Sets & Mixes', '00 Inbox', 'DULCI')  # DULCI: a friend's remixes, not for Spotify
DESC = 'Synced from my DJ library - do not edit by hand'
REDIRECT = 'http://127.0.0.1:8888/callback'
SCOPE = 'playlist-modify-private playlist-read-private'
HERE = os.path.dirname(os.path.abspath(__file__))

MIX_WORDS = re.compile(r'\b(mix|remix|edit|dub|rework|version|vip|bootleg|refix|rmx|extended|flip|mashup)\b', re.I)
BRACKETS = re.compile(r'[(\[][^)\]]*[)\]]')
FEAT_TAIL = re.compile(r'\s+(feat\.?|ft\.?|featuring)\s.*$', re.I)
ARTIST_SPLIT = re.compile(r'\s*(?:,|&|\bx\b|\bfeat\.|\bfeat\b|\bft\.|\bft\b|\bfeaturing\b|\bvs\.|\bvs\b|\band\b)\s*', re.I)


# ---------- matching (pure, tested in test_matching.py) ----------

def norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)).lower()
    return ' '.join(re.sub(r'[\W_]+', ' ', s).split())


def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def split_title(t):
    """'Title (Radio Edit) (X Remix) [Clean]' or 'Title - X Remix' -> ('Title', 'X Remix'):
    the first mix name that is a real version, else ''."""
    mixes = []
    m = re.search(r'\s+-\s+([^-]+)$', t)
    if m and (MIX_WORDS.search(m.group(1)) or re.search(r'remaster|\b(19|20)\d\d\b', m.group(1), re.I)):
        mixes.append(m.group(1))  # Spotify's ' - Extended Mix', ' - 2011 Remaster'
        t = t[:m.start()]
    m = re.search(r'\s+(extended( mix| version)?)\s*$', t, re.I)  # 'No Time Extended', no brackets
    if m:
        mixes.append(m.group(1))
        t = t[:m.start()]
    mixes += [g for g in re.findall(r'[(\[]([^)\]]*)[)\]]', t) if MIX_WORDS.search(g)]
    base = FEAT_TAIL.sub('', BRACKETS.sub(' ', t))
    return ' '.join(base.split()), next((x.strip() for x in mixes if mixkey(x)), '')


# Same recording as "no mix name": radio/single cuts, clean/explicit, remasters
NEUTRAL = re.compile(r'^(original )?(radio (edit|mix|version)|(single|short|main) (version|edit|mix)|orig(inal)?( mix| version)?'
                     r'|clean|explicit|dirty|edit|((19|20)\d\d )?(digital )?remaster(ed)?( (19|20)\d\d)?( version)?)?$')


def mixkey(mix):
    k = norm(mix)
    if k in ('extended', 'extended version'):
        return 'extended mix'
    return '' if NEUTRAL.match(k) else k


def artist_list(s):
    return [a for a in (norm(x) for x in ARTIST_SPLIT.split(BRACKETS.sub(' ', s))) if a]


def parse_naam(naam, artiest='', titel=''):
    """'Artist - Title (Mix)' -> list of readings {artist, title, mix}; both orders, since some
    names are 'Title (Mix) - Artist'. No ' - ': artist from the file tags, else None."""
    naam = naam.strip()
    if ' - ' not in naam and artiest.strip():
        t, mix = split_title(titel.strip() or naam)
        return [{'artist': artiest.strip(), 'title': t, 'mix': mix or split_title(naam)[1]}]
    if ' - ' not in naam:
        naam = re.sub(r'^\d{1,2}(-\d{1,2})?\.?\s+', '', naam)  # '01 360', '1-06 Killshot'
        t, mix = split_title(naam)
        return [{'artist': None, 'title': t, 'mix': mix}]
    naam = re.sub(r'^(premiere|exclusive)\b\s*[-:]?\s*(?=.+ - )', '', naam, flags=re.I)  # 'PREMIERE - A - T'
    segs = naam.split(' - ')
    for i in range(2, len(segs)):  # 'Artist - Album - 03 - Title', '... - A2 - Title', '... - 01 Title'
        m = re.match(r'^(?:[A-D]\d|\d{1,2})$', segs[i]) or re.match(r'^\d{2}\s+(?=\D)', segs[i])
        if m:
            rest = [x for x in [segs[i][m.end():].strip()] + segs[i + 1:] if x]
            if rest:  # 'Various - Album - A2 - Artist - Title': the artist comes after the number
                various = segs[0].strip().lower() in ('various', 'various artists', 'va') and len(rest) > 1
                naam = ' - '.join(rest if various else [segs[0]] + rest)
            break
    a, t = naam.split(' - ', 1)
    out = []
    pairs = ((a, t), (t, a))
    if BRACKETS.search(a) and not BRACKETS.search(t):
        pairs = pairs[::-1]  # 'Title (Mix) - Artist' is more likely: search that way first
    for artist, title in pairs:
        tt, mix = split_title(title)
        out.append({'artist': artist, 'title': tt, 'mix': mix or split_title(artist)[1]})  # 'Title - Artist (Mix)'
    return out


def score(p, dur_s, c):
    """0-1 for one reading p of a library name against Spotify track dict c."""
    base, sp_mix = split_title(c['name'])
    ts = ratio(norm(p['title']), norm(base))
    m1, m2 = mixkey(p['mix']), mixkey(sp_mix)
    # my extended/edit/remix vs Spotify's plain cut: accepted (right song), a hair below an exact version
    ms = 1.0 if m1 == m2 else .9 if not m2 else ratio(m1, m2)
    diff = abs(dur_s - c['duration_ms'] / 1000)
    ds = 1.0 if diff <= DUR_GOOD else max(0.0, (DUR_BAD - diff) / (DUR_BAD - DUR_GOOD))
    if p['artist'] is None:
        s, a_s = (.35 * ts + .15 * ms + .15 * ds) / .65, 1.0
    else:
        la, sa = artist_list(p['artist']), [x for a in c['artists'] for x in artist_list(a['name'])]
        a_s = max([ratio(' '.join(la), ' '.join(sa))] + [ratio(x, y) for x in la for y in sa])
        s = .35 * a_s + .35 * ts + .15 * ms + .15 * ds
    if a_s < .5 or ts < .5 or (m1 and m2 and ms < .8):
        return min(s, UNSURE - .01)  # other artist, other song or another remix
    if p['artist'] is None:  # only the title to go on: must be exact and the same length
        return s if ts > .95 and ms >= .8 and diff <= DUR_GOOD else min(s, MATCH - .01)
    if a_s < .8 or ts < .8 or ms < .8:
        return min(s, MATCH - .01)  # maybe right, but a human must confirm
    return max(s, MATCH)  # same artist, title and version: length alone doesn't reject it


def best(parses, dur_s, cands):
    return max(((score(p, dur_s, c), c) for p in parses for c in cands),
               key=lambda x: x[0], default=(0.0, None))


def track_uri(s):
    """'spotify:track:ID' or an open.spotify.com link -> 'spotify:track:ID', else None."""
    m = re.search(r'track[/:]([A-Za-z0-9]{22})', s)
    return 'spotify:track:' + m.group(1) if m else None


def level(s):
    return 'matched' if s >= MATCH else 'unsure' if s >= UNSURE else 'notfound'


def may_touch(pid, live_name, known_ids):
    """Only write to playlists this tool made (in playlists.json) that still carry our prefix."""
    return pid in known_ids and live_name.startswith(PREFIX)


# ---------- library ----------

def skipped(pad):
    return any(s in SKIP_DIRS or s.startswith('_') for s in pad.split('/')[:-1])


def in_only(top, only):
    return not only or top.split(' ')[0] == only


def playlist_name(pad):
    return PREFIX + pad.split('/')[0]  # one playlist per genre: sub-genres and energy levels together


# ---------- io ----------

def load_json(fp, default):
    if not os.path.exists(fp):
        return default
    with open(fp, encoding='utf-8') as f:
        return json.load(f)


def save_json(fp, data):
    with open(fp + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(fp + '.tmp', fp)  # never a half-written cache


def load_overrides(fp, pads):
    out = {}
    if not os.path.exists(fp):
        return out
    with open(fp, encoding='utf-8-sig', newline='') as f:
        for row in csv.reader(f, delimiter=';'):
            if len(row) < 2 or row[0].startswith('#') or row[0].strip().lower() == 'pad':
                continue
            pad, val = row[0].strip(), row[1].strip()
            uri = 'SKIP' if val.upper() == 'SKIP' else track_uri(val)
            if not uri:
                print(f'  overrides.csv: not a track uri, ignored: {pad};{val}')
            elif pad not in pads:
                print(f'  overrides.csv: pad not in library, ignored: {pad}')
            else:
                out[pad] = uri
    return out


def stop(f_pause, b):
    """Blocked: remember until when, and stop. Never sleep for hours."""
    until = time.time() + b.wait
    local = time.strftime('%Y-%m-%d %H:%M', time.localtime(until))
    save_json(f_pause, {'until': until, 'local': local, 'reason': b.reason})
    sys.exit(f'\nSpotify blocks us until {local} ({b.reason}), try again after that')


def write_csv(fp, header, rows):
    with open(fp, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(header)
        w.writerows(rows)


# ---------- spotify ----------

def connect():
    import spotipy
    from spotipy.oauth2 import SpotifyPKCE
    from spotipy.cache_handler import CacheFileHandler
    env = os.path.join(HERE, '.env')
    cid = None
    if os.path.exists(env):
        for line in open(env, encoding='utf-8'):
            k, _, v = line.partition('=')
            if k.strip() == 'SPOTIFY_CLIENT_ID':
                cid = v.strip().strip('"\'')
    if not cid:
        sys.exit(f'Put SPOTIFY_CLIENT_ID=... in {env} (see .env.example)')
    auth = SpotifyPKCE(client_id=cid, redirect_uri=REDIRECT, scope=SCOPE,
                       cache_handler=CacheFileHandler(cache_path=os.path.join(HERE, '.cache-token')))
    return Throttled(spotipy.Spotify(auth_manager=auth, requests_session=make_session()))


def make_session():
    """HTTP retries for 5xx only. A 429 must reach Throttled: urllib3 would otherwise sleep out
    a Retry-After of hours, and retrying during a block can extend it."""
    import requests
    from urllib3.util.retry import Retry
    retry = Retry(total=3, connect=3, read=False, status=3, backoff_factor=2,
                  status_forcelist=(500, 502, 503, 504), respect_retry_after_header=False,
                  allowed_methods=frozenset(['GET', 'POST', 'PUT', 'DELETE']))
    s = requests.Session()
    s.mount('https://', requests.adapters.HTTPAdapter(max_retries=retry))
    return s


class Blocked(Exception):
    """Spotify asked us to stay away for longer than MAX_WAIT seconds."""
    def __init__(self, wait, reason):
        super().__init__(wait, reason)
        self.wait, self.reason = wait, reason


class Throttled:
    """Wraps spotipy.Spotify: every call >= 1 s after the previous one (+ jitter), and 429s
    handled here: a short Retry-After is waited out, a long one raises Blocked."""
    def __init__(self, sp):
        self.sp, self.last = sp, 0.0

    def __getattr__(self, name):
        fn = getattr(self.sp, name)

        def call(*args, **kw):
            from spotipy import SpotifyException
            for _ in range(3):
                time.sleep(max(0.0, self.last + MIN_GAP + random.uniform(0, JITTER) - time.time()))
                self.last = time.time()
                try:
                    return fn(*args, **kw)
                except SpotifyException as e:
                    if e.http_status != 429:
                        raise
                    wait, reason = retry_after(e), e.reason or str(e.msg).split('\n')[-1].strip()
                    if wait > MAX_WAIT:
                        raise Blocked(wait, reason)
                    print(f'\n  rate limit ({reason}): waiting {wait} s', flush=True)
                    time.sleep(wait + 1)
            raise Blocked(BLOCK_GUESS, 'still rate limited after 3 short waits')
        return call


def retry_after(e):
    try:
        return int((e.headers or {}).get('Retry-After'))
    except (TypeError, ValueError):
        return BLOCK_GUESS  # shortcut: no/odd Retry-After treated as a 1 h block; refine if Spotify starts sending dates


def ident(t):
    """What a match depends on: the name, plus the tag artist when the name has none."""
    if ' - ' in t['naam'] or not (t.get('artiest') or '').strip():
        return t['naam']
    return f"{t['artiest']} - {t.get('titel') or ''} | {t['naam']}"


def find(sp, t):
    naam, dur_s = ident(t), (t.get('duur') or 0) * 60
    parses = parse_naam(t['naam'], t.get('artiest') or '', t.get('titel') or '')
    p = parses[0]
    cands = {}
    queries = []
    if p['artist']:
        first = ARTIST_SPLIT.split(BRACKETS.sub(' ', p['artist']))[0].strip()
        queries.append('track:"%s" artist:"%s"' % (p['title'].replace('"', ' '), first.replace('"', ' ')))
    queries.append(' '.join(x for x in (p['artist'], p['title'], p['mix']) if x).replace('"', ' '))
    s, c = 0.0, None
    for q in queries:
        for item in sp.search(q=q, type='track', limit=10)['tracks']['items']:
            if item and item.get('uri'):
                cands[item['uri']] = item
        s, c = best(parses, dur_s, list(cands.values()))
        if s >= UNSURE:
            break  # plain query only when the filtered one gave nothing usable
    name = (', '.join(a['name'] for a in c['artists']) + ' - ' + c['name']) if c else ''
    return {'naam': naam, 'uri': c['uri'] if c else None, 'score': round(s, 3), 'name': name}


def my_playlists(sp, me):
    out, page = {}, sp.current_user_playlists(limit=50)
    while page:
        for p in page['items']:
            if p and p['owner']['id'] == me:
                out[p['id']] = p['name']
        page = sp.next(page) if page['next'] else None
    return out


def playlist_uris(sp, pid):
    out, page = [], sp.playlist_items(pid, fields='items(item(uri),track(uri)),next', limit=100)
    while page:
        # Spotify renamed 'track' to 'item' in 2026: with only 'track' every playlist read as empty
        out += [t['uri'] for t in (i.get('item') or i.get('track') for i in page['items']) if t and t.get('uri')]
        page = sp.next(page) if page['next'] else None
    return out


def put(sp, pid, uris):
    sp.playlist_replace_items(pid, uris[:100])  # PUT replaces (also with [] = empty)
    for i in range(100, len(uris), 100):
        sp.playlist_add_items(pid, uris[i:i + 100])


def sync_playlists(sp, a, tracks, status, f_pl, dry):
    """Make the DJ playlists equal to the genres. Returns counts per outcome."""
    # 3. desired playlists
    want = {}
    order = sorted(tracks, key=lambda t: (t.get('bpm') or 0, t['naam'].lower()))
    for t in order:
        st, uri = status(t['pad'])
        if st == 'matched':
            name = playlist_name(t['pad'])
            if uri not in want.setdefault(name, []):
                want[name].append(uri)

    # 4. sync
    me = sp.me()['id']
    live = my_playlists(sp, me)
    known = load_json(f_pl, {})                      # name -> id
    known = {n: i for n, i in known.items() if i in live}  # deleted by hand: recreate if needed
    for pid, n in live.items():
        if n in want and n not in known:  # adopt ours if playlists.json was lost; never a hand-made 'DJ · ...' list
            known[n] = pid
    known_ids = set(known.values())
    mine = lambda n: in_only(n[len(PREFIX):], a.only)
    gone = [n for n in known if mine(n) and n not in want]
    count = {'created': 0, 'updated': 0, 'unchanged': 0, 'empty': 0, 'pruned': 0, 'not ours': 0}
    for name in sorted(set(want) | set(gone)):
        uris = want.get(name, [])
        pid = known.get(name)
        if not pid:
            print(f'  create    {name} ({len(uris)})')
            count['created'] += 1
            if not dry:
                pid = sp.current_user_playlist_create(name, public=False, description=DESC)['id']  # POST /me/playlists: /users/{id}/playlists gives 403 in dev mode
                known[name] = pid
                save_json(f_pl, known)  # at once: a block halfway must not lose the id
                put(sp, pid, uris)
            continue
        if not may_touch(pid, live[pid], known_ids):
            print(f'  NOT OURS  {name} -> live name "{live[pid]}", left alone')
            count['not ours'] += 1
            continue
        cur = playlist_uris(sp, pid)
        if not uris and a.prune:
            print(f'  prune     {name} (unfollow, {len(cur)} tracks)')
            count['pruned'] += 1
            if not dry:
                sp.current_user_unfollow_playlist(pid)
                del known[name]
                save_json(f_pl, known)
            continue
        if not uris:  # folder lost all matched tracks: empty it, keep it (--prune deletes)
            print(f'  empty     {name} (-{len(cur)})')
            count['empty'] += 1
            if cur and not dry:
                put(sp, pid, [])
            continue
        if cur == uris:
            count['unchanged'] += 1
            continue
        add, rem = len(set(uris) - set(cur)), len(set(cur) - set(uris))
        print(f'  update    {name} +{add} -{rem}' + (' (order)' if not add and not rem else ''))
        count['updated'] += 1
        if not dry:
            put(sp, pid, uris)
    if not dry:
        save_json(f_pl, known)
    return count


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true', help='really write to Spotify')
    ap.add_argument('--prune', action='store_true', help='delete (unfollow) our playlists that became empty')
    ap.add_argument('--only', help='one genre number, e.g. 03')
    ap.add_argument('--lib', default=LIB)
    ap.add_argument('--max-searches', type=int, default=MAX_SEARCHES, help='tracks to search this run')
    ap.add_argument('--force', action='store_true', help='start even though pauze.json says we are blocked')
    a = ap.parse_args()
    sys.stdout.reconfigure(errors='replace', line_buffering=True)  # live output, also when piped
    import logging
    logging.basicConfig(format='\n  %(asctime)s %(name)s: %(message)s', datefmt='%H:%M:%S', stream=sys.stdout)
    logging.getLogger('urllib3.util.retry').setLevel(logging.DEBUG)  # shows 5xx retries as they happen
    dry = not a.apply

    lib = load_json(a.lib, None) or sys.exit(f'not found: {a.lib}')
    state = os.path.join(os.path.dirname(os.path.abspath(a.lib)), 'spotify')
    os.makedirs(state, exist_ok=True)
    f_cache, f_pl = os.path.join(state, 'matches.json'), os.path.join(state, 'playlists.json')
    all_tracks = [t for t in lib['tracks'] if not skipped(t['pad']) and '/' in t['pad']]
    all_pads = {t['pad'] for t in lib['tracks']}
    tracks = [t for t in all_tracks if in_only(t['pad'].split('/')[0], a.only)]
    overrides = load_overrides(os.path.join(state, 'overrides.csv'), all_pads)
    cache = load_json(f_cache, {})
    f_pause = os.path.join(state, 'pauze.json')
    pause = load_json(f_pause, {})
    if pause.get('until', 0) > time.time() and not a.force:
        sys.exit(f"Spotify blocks us until {pause['local']} ({pause['reason']}), try again after that "
                 "(--force starts anyway, but a call during a block can extend it)")
    sp = connect()
    print('DRY RUN (nothing is written to Spotify; add --apply)' if dry else 'APPLY')

    # 1. match: overrides win, then cache, then a moved track (same naam), then search
    by_naam = {v['naam']: k for k, v in cache.items()}
    todo = []
    for t in tracks:
        pad, naam = t['pad'], ident(t)
        if pad in overrides or (pad in cache and cache[pad]['naam'] == naam):
            continue
        old = by_naam.get(naam)
        if old and old in cache:
            cache[pad] = dict(cache[old])
            if old not in all_pads:
                del cache[old]
        else:
            todo.append(t)
    run = todo[:max(0, a.max_searches)]
    left = len(todo) - len(run)
    print(f'{len(tracks)} tracks, {len(todo)} to search, {len(run)} this run')
    cnt, saved = {'matched': 0, 'unsure': 0, 'notfound': 0}, '-'
    try:
        for i, t in enumerate(run, 1):
            e = cache[t['pad']] = find(sp, t)
            cnt[level(e['score'])] += 1
            if i % 50 == 0:
                save_json(f_cache, cache)
                saved = time.strftime('%H:%M')
            print(f'\r  search {i}/{len(run)} - matched {cnt["matched"]}, unsure {cnt["unsure"]}, '
                  f'not found {cnt["notfound"]} - last save {saved}', end='', flush=True)
    except Blocked as b:
        stop(f_pause, b)  # the finally below still saves the cache
    finally:
        save_json(f_cache, cache)
    if run:
        print()

    def status(pad):
        o = overrides.get(pad)
        if o:
            return ('skip', None) if o == 'SKIP' else ('matched', o)
        e = cache.get(pad)
        if not e:
            return 'unsearched', None
        return level(e['score']), e['uri']

    # 2. reports (over the whole library cache, so --only doesn't shrink them)
    nf, un = [], []
    for t in all_tracks:
        st, _ = status(t['pad'])
        e = cache.get(t['pad'], {})
        if st == 'notfound':
            nf.append([t['pad'], t['naam'], e.get('name', ''), e.get('score', '')])
        elif st == 'unsure':
            un.append([t['pad'], t['naam'], e['name'], e['uri'], e['score']])
    write_csv(os.path.join(state, 'niet_op_spotify.csv'), ['pad', 'naam', 'best candidate', 'score'], nf)
    write_csv(os.path.join(state, 'onzeker.csv'), ['pad', 'naam', 'candidate name', 'uri', 'score'],
              sorted(un, key=lambda r: -r[4]))

    if left:
        print(f'{left} tracks still to search: run again later. Their genres fill up then.')
    try:
        count = sync_playlists(sp, a, tracks, status, f_pl, dry)
    except Blocked as b:
        stop(f_pause, b)

    # 5. summary
    per = {}
    for t in tracks:
        g = per.setdefault(t['pad'].split('/')[0], {})
        st = status(t['pad'])[0]
        g[st] = g.get(st, 0) + 1
    cols = ['matched', 'unsure', 'notfound', 'skip', 'unsearched']
    print(f'\n{"genre":34}' + ''.join(f'{c:>11}' for c in cols) + '    match %')
    for g in sorted(per):
        n = sum(per[g].values())
        print(f'{g:34}' + ''.join(f'{per[g].get(c, 0):>11}' for c in cols) + f'{100 * per[g].get("matched", 0) / n:>11.0f}')
    tot = {c: sum(p.get(c, 0) for p in per.values()) for c in cols}
    print(f'{"TOTAL":34}' + ''.join(f'{tot[c]:>11}' for c in cols)
          + f'{100 * tot["matched"] / max(1, len(tracks)):>11.0f}')
    if count:
        print('\nplaylists: ' + ', '.join(f'{v} {k}' for k, v in count.items() if v or k in ('created', 'updated', 'unchanged')))
    print(f'reports in {state}' + ('\nDRY RUN: run again with --apply to write this to Spotify' if dry and count else ''))


if __name__ == '__main__':
    main()

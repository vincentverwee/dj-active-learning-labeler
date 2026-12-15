#!/usr/bin/env python3
"""DJ-inbox sorteerder, versie 2 (4 dec 2026). Twee meningen: naam/kennis (Claude) + geluid (musicnn + Discogs-EffNet).

Gebruik (in WSL via wsl-run.sh, in deze map). Verplaatsen doet de app; dit script analyseert alleen:
  python3 sorteer.py mappen          -> toont de genre-codes (gelezen van schijf)
  python3 sorteer.py analyse         -> analyseert '00 Inbox' (herhalen tot KLAAR)
  python3 sorteer.py leer            -> vingerafdrukken bibliotheek bijwerken (herhalen tot KLAAR)
  python3 sorteer.py undo [run-id]   -> zet een run terug (standaard de laatste; ook wat de app half terugzette)
  python3 sorteer.py runs            -> toont alle runs in het log
"""
import os, sys, csv, json, re, subprocess, datetime, collections, time, contextlib
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
INBOX = os.path.join(ROOT, '00 Inbox')
MENS = os.path.join(HERE, 'menselijke_labels.csv')   # tracks waarvan Vincent zelf genre/energie koos
NIET_TRAINEN = {'DULCI'}   # subfolders shown in the app/map but never trained on (a friend's messy remixes)
MENS_GEWICHT = 5      # telt zoveel keer zwaarder bij het leren
MENS_ALLEEN = 20      # vanaf zoveel eigen energie-labels in een genre: energie enkel op Vincents labels
LOG = os.path.join(ROOT, '_verplaatslog.csv')
FP_DIR = os.path.join(HERE, 'fingerprints')
LIB_FP = os.path.join(FP_DIR, 'bibliotheek.npz')
INBOX_FP = os.path.join(FP_DIR, 'inbox.npz')
ANALYSE = os.path.join(HERE, 'inbox_analyse.csv')
AUDIO = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aiff', '.aif'}
BUDGET = 140          # seconden per aanroep (device_bash stopt na 180 s)
WORKERS = 1           # processen in drops.py
DIM = 2006 + 1280 + 400   # musicnn (MSD+MTT) + EffNet-embedding + 400 Discogs-stijlen


# ---------- mappen (altijd van schijf) ----------
def _subdirs(rel):
    full = os.path.join(ROOT, rel)
    return sorted(d for d in os.listdir(full) if os.path.isdir(os.path.join(full, d)))


def genres():
    """code -> (map, [energieniveaus])"""
    out = {}
    for d in sorted(os.listdir(ROOT)):
        if d.startswith(('_', '00')) or not os.path.isdir(os.path.join(ROOT, d)):
            continue
        m = re.match(r'^(\d+[a-z]?)\s', d)
        code = m.group(1) if m else d
        subs = _subdirs(d)
        named = [s for s in subs if not re.match(r'^\d', s)]
        for s in named:                                  # 01: Feest / Meezingers / Remixes, 09: Ravermeister
            tiers = [t for t in _subdirs(d + '/' + s) if re.match(r'^\d', t)]
            out[f'{code}-{s}'] = (d + '/' + s, tiers)
        if len(named) < len(subs) or not subs:           # own levels next to named subgenres (09) or none
            out[code] = (d, [s for s in subs if re.match(r'^\d', s)])
    return out


def resolve(keuze, G):
    k = keuze.strip()
    if k.upper() == 'X':
        return 'X'
    if k in G:
        return k
    for code, (path, _) in G.items():
        if k.lower() in (path.lower(), path.split('/')[-1].lower(), code.lower()):
            return code
    return None          # nieuwe map


def label(rel, G):
    """genre-code en energieniveau van een bibliotheekpad"""
    d = os.path.dirname(rel)
    best = None
    for code, (path, tiers) in G.items():
        if d == path or d.startswith(path + '/'):
            if best is None or len(path) > len(G[best][0]):
                best = code
    if best is None:
        return None, ''
    rest = d[len(G[best][0]):].strip('/').split('/')[0]
    return best, (rest if rest in G[best][1] else '')


# ---------- bestandsnamen & dubbels (ongewijzigd) ----------
def clean(fn, artist=''):
    n, x = os.path.splitext(fn)
    m = re.match(r'^\d+-([^ ]+?)-([^ ]+)-[a-z0-9]+$', n)          # scene-naam 01-artiest-titel-groep
    if m and ' ' not in n:
        n = (m.group(1) + ' - ' + m.group(2)).replace('_', ' ').title()
    n = re.sub(r'\s*-\s*\d{3}\s*kbps$', '', n, flags=re.I)   # YouTube rip '- 320 kbps': before the '- 01 -' rules eat it
    n = re.sub(r'^\[\d{1,3}\]\s*(-\s*)?', '', n)  # '[01] ' and '[9] - 09 - '
    n = re.sub(r'^\d{1,2}-\d{1,3}\s+', '', n)
    n = re.sub(r'\s+-\s+-\s+', ' - ', n)  # 'Artist - - Title'
    n = re.sub(r'^.+?\bCD ?\d+ - \d{1,3} - (.+ - .+)$', r'\1', n)  # 'Compilation CD1 - 7 - Artist - Title'
    n = re.sub(r'^.+?\bCD ?\d+ - \d{1,3} - (.+)$', r'\1', n)  # 'Compilation CD1 - 7 - Title' : artist tag added below
    n = re.sub(r'^Dj\b', 'DJ', n)
    n = re.sub(r'^(.+?) - .+? \d{1,3} - (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) -\d+- (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) - [^-]+? - \d{1,3} - (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) - .+? CD \(\w\) - \d+ - (.+)$', r'\1 - \2', n)
    # 'Artist - EP Name - 01 Title'; on a VA release the rest is 'Artist - Title' itself
    n = re.sub(r'^(.+?) - [^-]+? - \d{2,3}\s+(?=\D)(.+)$',  # 2+ digits: not '- 2 Step Mix'
               lambda m: m.group(2) if ' - ' in m.group(2) else m.group(1) + ' - ' + m.group(2), n)
    n = re.sub(r'^(.+?) - \d{1,3} - (.+)$', r'\1 - \2', n)  # 'Artist - 01 - Title' (after the album rules above)
    n = re.sub(r'\s*\[[^\]\s]*[A-Z]{2,}\d{2,}[^\]\s]*\]', '', n)  # catalogue number '[†DK011†]'
    n = re.sub(r'-\d{3}k$', '', n)  # '-320k'
    for p in [r'\[\s*free[^\]]*\]', r'\[spotify-downloader\.com\]', r'-?\s*www\.[^\s]+',
              r'official (lyrics )?(video|audio)', r'lyrics video', r'\s\(\d\)$', r'\[out now\]',
              r' - HD', r'_FINAL_MASTERED']:
        n = re.sub(p, '', n, flags=re.I)
    n = re.sub(r'\s*[(\[]\s*[)\]]', '', n)   # '()' left by '(Official Video)'
    n = re.sub(r'^(\d{1,4}\s*[-._]\s*)+(?=\D)', '', n)
    n = re.sub(r'^\d{1,3}\s+(?=[A-Za-z])', '', n)
    n = n.replace('_', ' ') if n.count('_') >= 2 and ' ' not in n else n
    n = re.sub(r'\s{2,}', ' ', n).strip(' -._')
    artist = re.split(r'\s*[;/]\s*', artist)[0] if artist else artist
    if artist and re.match(r'^[A-D]\d?\.\s+' + re.escape(artist.strip()), n, re.I):  # vinyl side 'A. Artist - Title'
        n = re.sub(r'^[A-D]\d?\.\s+', '', n)
    if artist and ' - ' not in n and artist.lower() not in n.lower():
        n = artist.strip() + ' - ' + n
    return n + x.lower()


def norm(p):
    n = os.path.splitext(clean(os.path.basename(p)))[0].lower()
    n = re.sub(r'-[0-9a-f]{8}$', '', n)
    n = re.sub(r'\[[^\]]*\]', '', n)
    n = re.sub(r'\b(x|and|feat|ft|vs)\b|&|,', '', n)
    return re.sub(r'[^a-z0-9]', '', n)


def library_files():
    out = []
    for dp, dn, fs in os.walk(ROOT, followlinks=True):
        rel = os.path.relpath(dp, ROOT)
        top = rel.split(os.sep)[0]
        if top.startswith('_') or top == '00 Inbox' or rel == '.':
            continue
        out += [os.path.join(rel, f) for f in fs if os.path.splitext(f)[1].lower() in AUDIO]
    return sorted(out)


def _skip_inbox(dp):
    # mappen in de inbox die met '_' beginnen (_Nakijken, _Training, _Controle) niet sorteren
    return any(part.startswith('_') for part in os.path.relpath(dp, INBOX).split(os.sep))


def inbox_files():
    return sorted(os.path.relpath(os.path.join(dp, f), ROOT) for dp, _, fs in os.walk(INBOX, followlinks=True)
                  if not _skip_inbox(dp) for f in fs if os.path.splitext(f)[1].lower() in AUDIO)


# ---------- geluidsvingerafdruk (musicnn) ----------
NETS = None


def _build(model):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import warnings; warnings.filterwarnings('ignore')
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    tf.get_logger().setLevel('ERROR')
    from musicnn import models
    g = tf.Graph()
    with g.as_default():
        with tf.name_scope('model'):
            x = tf.compat.v1.placeholder(tf.float32, [None, _nf(), 96])
            tr = tf.compat.v1.placeholder(tf.bool)
            y, *_, maxp, pen = models.define_model(x, tr, model, 50)
            ny = tf.nn.sigmoid(y)
        s = tf.compat.v1.Session(graph=g)
        tf.compat.v1.train.Saver().restore(s, os.path.dirname(models.__file__) + '/' + model + '/')
    return s, x, tr, [ny, maxp, pen]


def _nf():
    import librosa
    return librosa.time_to_frames(3, sr=16000, n_fft=512, hop_length=256) + 1


def _init():
    global NETS
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        NETS = [_build('MSD_musicnn'), _build('MTT_musicnn'), _effnet()]


def _effnet():
    import essentia, essentia.standard as es
    essentia.log.warningActive = False
    essentia.log.infoActive = False
    emb = es.TensorflowPredictEffnetDiscogs(graphFilename=os.path.join(FP_DIR, 'discogs-effnet-bs64-1.pb'),
                                            output='PartitionedCall:1')
    head = es.TensorflowPredict2D(graphFilename=os.path.join(FP_DIR, 'genre_discogs400-discogs-effnet-1.pb'),
                                  input='serving_default_model_Placeholder', output='PartitionedCall:0')
    return emb, head


def _probe(path):
    j = json.loads(subprocess.run(['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format', path],
                                  capture_output=True).stdout or '{}')
    fm = j.get('format', {})
    tg = {k.lower(): v for k, v in fm.get('tags', {}).items()}
    return float(fm.get('duration', 0) or 0), int(fm.get('bit_rate', 0) or 0) // 1000, tg


def _fingerprint(rel):
    import numpy as np, librosa
    path = os.path.join(ROOT, rel)
    try:
        d, br, tg = _probe(path)
        starts = [d * p for p in (0.25, 0.5, 0.75)] if d > 60 else [0]
        nf, mels, E = _nf(), [], []
        for st in starts:
            raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-ss', str(st), '-t', '15', '-i', path,
                                  '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True,
                                 timeout=60).stdout
            y = np.frombuffer(raw, dtype=np.float32)
            if len(y) < 16000 * 4:
                continue
            E.append(NETS[2][0](y.copy()))
            m = librosa.feature.melspectrogram(y=y, sr=16000, hop_length=256, n_fft=512, n_mels=96).T
            m = np.log10(10000 * m + 1)
            mels += [m[t:t + nf] for t in range(0, m.shape[0] - nf + 1, nf)]
        if not mels:
            return rel, None, (d, br, tg), 'te kort of onleesbaar'
        b = np.array(mels, dtype=np.float32)
        parts = []
        for s, x, tr, outs in NETS[:2]:
            ny, mp, pen = s.run(outs, {x: b, tr: False})
            parts += [ny.mean(0), pen.mean(0), mp.mean(0)]
        E = np.vstack(E)
        parts += [E.mean(0), NETS[2][1](E).mean(0)]
        return rel, np.concatenate(parts).astype(np.float32), (d, br, tg), None
    except Exception as e:
        return rel, None, (0, 0, {}), str(e)


def _load(fp):
    import numpy as np
    if not os.path.exists(fp):
        return {}
    z = np.load(fp, allow_pickle=True)
    return {p: v for p, v in zip(z['paths'], z['vecs'])}


def _save(d, fp):
    import numpy as np
    os.makedirs(FP_DIR, exist_ok=True)
    ps = sorted(d)
    tmp = fp + '.tmp.npz'
    np.savez(tmp, paths=np.array(ps), vecs=np.stack([d[k] for k in ps]) if ps else np.zeros((0, 0)))
    os.replace(tmp, fp)


def _compute(todo, store, fp, on_meta=None):
    """vingerafdrukken berekenen tot het tijdsbudget op is; geeft aantal dat nog overblijft"""
    t0, n = time.time(), 0
    if todo:
        _init()                             # één proces: meerdere TF-processen liepen vast
        for rel, vec, meta, err in map(_fingerprint, todo):
            n += 1
            if vec is not None:
                store[rel] = vec
            else:
                print('\nprobleem:', rel, '-', err)
            if on_meta:
                on_meta(rel, meta, vec is not None)
            bar = '#' * (20 * n // len(todo))
            print(f'\r  [{bar:<20}] {n}/{len(todo)}  {os.path.basename(rel)[:45]:<45}', end='', flush=True)
            if time.time() - t0 > BUDGET:
                break
        print()
    _save(store, fp)
    return len(todo) - n


def leer(quiet=False):
    """bibliotheek-vingerafdrukken in lijn brengen met de mappen; verplaatste bestanden opnieuw koppelen"""
    lib = {p: v for p, v in _load(LIB_FP).items() if v.shape[0] == DIM}   # oude formaten opnieuw berekenen
    files = library_files()
    fs = set(files)
    gone = {p: v for p, v in lib.items() if p not in fs}
    lib = {p: v for p, v in lib.items() if p in fs}
    relinked = 0
    # hernoemd of verplaatst (app, hernoemen, sorteerder): via het log terug naar de oude naam
    terug = {}
    for r in log_rows():
        terug[r['nieuw pad']] = r['oud pad']
    inb = _load(INBOX_FP)
    for p in files:
        if p in lib:
            continue
        q, n = p, 0
        while q in terug and n < 30:
            q = terug[q]; n += 1
            if q in gone or q in inb:
                lib[p] = gone.pop(q) if q in gone else inb[q]
                relinked += 1
                break
    by_name = collections.defaultdict(list)
    for p, v in gone.items():
        by_name[os.path.basename(p)].append(v)
    for p in files:                                  # zelf verplaatst -> zelfde bestandsnaam, nieuwe map
        if p not in lib and by_name.get(os.path.basename(p)):
            lib[p] = by_name[os.path.basename(p)].pop()
            relinked += 1
    todo = [p for p in files if p not in lib]
    left = _compute(todo, lib, LIB_FP)
    if not quiet or left:
        print(f'bibliotheek: {len(lib)}/{len(files)} met vingerafdruk, {relinked} verplaatste herkend'
              + (f' - nog {left}, roep opnieuw aan' if left else ' - KLAAR'))
    return left


# ---------- model ----------

# ---------- Vincents eigen labels ----------
def mens_labels():
    """Paden (huidige locatie) van tracks waarvan Vincent zelf het niveau/genre koos.
    Verplaatste tracks worden via het log gevolgd naar hun nieuwe plek."""
    if not os.path.exists(MENS):
        return set()
    rows = list(csv.DictReader(open(MENS, encoding='utf-8-sig'), delimiter=';'))
    nieuw = {r['oud pad']: r['nieuw pad'] for r in log_rows()}
    out, gewijzigd = set(), False
    for r in rows:
        p = volg(r['pad'], nieuw)
        if p and p != r['pad']:
            r['pad'] = p; gewijzigd = True
        if p:
            out.add(p)
    if gewijzigd:
        _mens_write(rows)
    return out


@contextlib.contextmanager
def veilig(fp, **kw):
    """write to fp.tmp, then replace fp: an interrupted write never leaves a half file"""
    with open(fp + '.tmp', 'w', **kw) as f:
        yield f
    os.replace(fp + '.tmp', fp)


def _mens_write(rows):
    # one row per pad (the oldest): following moves can make two old rows point at the same new pad
    seen = set(); rows = [r for r in rows if not (r['pad'] in seen or seen.add(r['pad']))]
    with veilig(MENS, newline='', encoding='utf-8-sig') as f:   # closed: it is read again in the same run
        w = csv.DictWriter(f, fieldnames=['pad', 'bron', 'datum'], delimiter=';')
        w.writeheader(); w.writerows(rows)


def mens_toevoegen(paden, bron):
    rows = list(csv.DictReader(open(MENS, encoding='utf-8-sig'), delimiter=';')) if os.path.exists(MENS) else []
    have = {r['pad'] for r in rows}
    d = datetime.date.today().isoformat()
    rows += [{'pad': p, 'bron': bron, 'datum': d} for p in paden if p not in have]
    _mens_write(rows)

def volg(p, nieuw=None):
    """huidige plek van een pad: volgt het log (oud -> nieuw) zolang het bestand er niet meer staat; None als weg"""
    if nieuw is None:
        nieuw = {r['oud pad']: r['nieuw pad'] for r in log_rows()}
    n = 0
    while not os.path.exists(os.path.join(ROOT, p)) and p in nieuw and n < 30:
        p = nieuw[p]; n += 1
    return p if os.path.exists(os.path.join(ROOT, p)) else None


TESTSET = os.path.join(HERE, 'testset.csv')
TEST_N = 60


def testset():
    """{huidig pad: (genre, niveau)} van de vaste testset: eigen labels waar nooit op getraind wordt.
    Bestaat testset.csv niet, dan wordt ze één keer bevroren: 60 eigen labels met een niveau, verspreid over
    genre x niveau (seed 0), random-kaart-antwoorden van de Unsure-tegel eerst. Labels zoals op dat moment."""
    import random
    nieuw = {r['oud pad']: r['nieuw pad'] for r in log_rows()}
    if not os.path.exists(TESTSET):
        G = genres()
        mens = sorted(mens_labels())
        uns = os.path.join(HERE, 'unsure_antwoorden.csv')
        rnd = {volg(r['pad'], nieuw) for r in csv.DictReader(open(uns, encoding='utf-8-sig'), delimiter=';')
               if r.get('source') == 'random'} if os.path.exists(uns) else set()
        cel = collections.defaultdict(list)            # (genre, niveau) -> paden
        for p in mens:
            g, t = label(p, G)
            if g and t and not g.startswith('11'):
                cel[(g, t)].append(p)
        R = random.Random(0)
        for k in cel:
            R.shuffle(cel[k]); cel[k].sort(key=lambda p: p not in rnd)   # random-kaarten vooraan, stabiel
        kies, keys = [], sorted(cel)
        while len(kies) < TEST_N and any(cel[k] for k in keys):
            for k in keys:
                if cel[k] and len(kies) < TEST_N:
                    kies.append((cel[k].pop(0), *k))
        d = datetime.date.today().isoformat()
        with open(TESTSET, 'w', newline='', encoding='utf-8-sig') as f:     # closed before it is read back below
            w = csv.writer(f, delimiter=';')
            w.writerow(['pad', 'genre', 'niveau', 'datum']); w.writerows([(p, g, t[:1], d) for p, g, t in kies])
    out = {}
    for r in csv.DictReader(open(TESTSET, encoding='utf-8-sig'), delimiter=';'):
        p = volg(r['pad'], nieuw)
        if p:
            out[p] = (r['genre'], r['niveau'])
    return out


def _mk(k, n):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(), PCA(min(k, n - 1), random_state=0), LogisticRegression(C=0.003, max_iter=4000))


def _train_data():
    """G, rijen (pad, genre, niveau), X, y en per genre de energie-rijen + gewichten, zoals het model ze gebruikt.
    De testset (testset.csv) zit er nooit in."""
    import numpy as np
    G = genres()
    lib = _load(LIB_FP)
    test = testset()
    rows = [(p, *label(p, G)) for p in lib if p not in test and not any(f'/{d}/' in p for d in NIET_TRAINEN)]
    rows = [r for r in rows if r[1]]
    X = np.stack([lib[p] for p, _, _ in rows])
    y = np.array([g for _, g, _ in rows])
    # energie: Vincents eigen labels tellen MENS_GEWICHT keer; vanaf MENS_ALLEEN eigen labels enkel die
    mens = mens_labels()
    h = np.array([p in mens for p, _, _ in rows])
    energie = {}
    for g in G:
        idx = [i for i, (_, gg, t) in enumerate(rows) if gg == g and t]
        eigen = [i for i in idx if h[i]]
        if len(eigen) >= MENS_ALLEEN and len({rows[i][2] for i in eigen}) >= 2:
            idx = eigen
        if len({rows[i][2] for i in idx}) >= 2:
            energie[g] = (idx, np.where(h[idx], MENS_GEWICHT, 1.0))
    return G, rows, X, y, energie


def _model():
    import numpy as np
    G, rows, X, y, energie = _train_data()
    gm = _mk(256, len(X)).fit(X, y)
    tm = {g: _mk(32, len(idx)).fit(X[idx], np.array([rows[i][2] for i in idx]), logisticregression__sample_weight=w)
          for g, (idx, w) in energie.items()}
    return G, gm, tm


def _cv_proba(X, y, k, w=None):
    """Out-of-fold kansen: elke track gescoord door een model dat zijn eigen label niet zag.
    Klassen met < 2 tracks worden overgeslagen (rij None); folds = min(5, kleinste klasse)."""
    import numpy as np, collections
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    c = collections.Counter(y)
    keep = np.array([c[v] >= 2 for v in y])
    out = [None] * len(y)
    classes = sorted(set(y[keep]))                       # cross_val_predict orders columns like np.unique
    if len(classes) < 2:
        return out
    folds = min(5, min(c[v] for v in classes))
    n = int(keep.sum()); n_train = n - -(-n // folds)    # smallest training fold
    P = cross_val_predict(_mk(k, n_train), X[keep], y[keep], cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                          method='predict_proba', params=None if w is None else {'logisticregression__sample_weight': w[keep]})
    for i, row in zip(np.flatnonzero(keep), P):
        out[i] = dict(zip(classes, map(float, row)))
    return out


def oof():
    """{pad: (genre-kansen, energie-kansen binnen het huidige genre of None)}, alles out-of-fold."""
    import numpy as np
    G, rows, X, y, energie = _train_data()
    gp, ep = _cv_proba(X, y, 256), [None] * len(rows)
    for g, (idx, w) in energie.items():
        yt = np.array([rows[i][2] for i in idx])
        for i, r in zip(idx, _cv_proba(X[idx], yt, 32, w)):
            ep[i] = r
        trained = set(idx)
        rest = [i for i, (_, gg, t) in enumerate(rows) if gg == g and t and i not in trained]
        if rest:                                         # not trained on (MENS_ALLEEN): the full model is already out-of-sample
            m = _mk(32, len(idx)).fit(X[idx], yt, logisticregression__sample_weight=w)
            for i, row in zip(rest, m.predict_proba(X[rest])):
                ep[i] = dict(zip(m.classes_, map(float, row)))
    return {p: (gp[i], ep[i]) for i, (p, _, _) in enumerate(rows)}


def guess(vec, G, gm, tm):
    pr = dict(zip(gm.classes_, gm.predict_proba(vec[None])[0]))
    top = sorted(pr, key=pr.get, reverse=True)
    return pr, top


def tier_for(g, vec, G, tm):
    tiers = G[g][1]
    if not tiers:
        return ''
    if g in tm:
        return tm[g].predict(vec[None])[0]
    return tiers[len(tiers) // 2]                    # nog niks om van te leren: middelste niveau


# ---------- analyse ----------
HDR = ['pad', 'artiest', 'titel', 'genre_tag', 'bpm', 'duur_min', 'kbps', 'dubbel_van',
       'geluid_1', 'kans_1', 'geluid_2', 'kans_2', 'energie_geluid']


def analyse():
    if leer(quiet=True):
        print('eerst de bibliotheek bijwerken - roep opnieuw aan')
        return
    files = inbox_files()
    have = {}
    if os.path.exists(ANALYSE):
        have = {r['pad']: r for r in csv.DictReader(open(ANALYSE, encoding='utf-8'))}
    have = {k: v for k, v in have.items() if k in files}
    inb = {p: v for p, v in _load(INBOX_FP).items() if p in files}

    def meta(rel, m, ok):
        d, br, tg = m
        tb = tg.get('tbpm') or tg.get('bpm') or ''
        try:
            tb = '' if float(tb) < 40 else tb
        except ValueError:
            tb = ''
        have[rel] = dict(pad=rel, artiest=tg.get('artist', ''), titel=tg.get('title', ''),
                         genre_tag=tg.get('genre', ''), bpm=tb, duur_min=round(d / 60, 1), kbps=br)
    todo = [f for f in files if f not in have or f not in inb]
    left = _compute(todo, inb, INBOX_FP, meta)
    rows = [have[f] for f in files if f in have]
    if not left:
        G, gm, tm = _model()
        idx = {norm(p): p for p in library_files()}
        seen = {}
        for r in rows:
            k = norm(r['pad'])
            r['dubbel_van'] = idx.get(k) or seen.get(k, '')
            seen.setdefault(k, r['pad'])
            if r['pad'] in inb:
                pr, top = guess(inb[r['pad']], G, gm, tm)
                r.update(geluid_1=top[0], kans_1=f'{pr[top[0]]:.2f}', geluid_2=top[1], kans_2=f'{pr[top[1]]:.2f}',
                         energie_geluid=tier_for(top[0], inb[r['pad']], G, tm))
    w = csv.DictWriter(open(ANALYSE, 'w', newline='', encoding='utf-8'), fieldnames=HDR, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    print(f'{len(files) - left}/{len(files)} geanalyseerd' + (f' - nog {left}, roep opnieuw aan' if left else ' - KLAAR'))
    if not left:
        for r in rows:
            print(' | '.join(str(r.get(h, '')) for h in HDR))


# ---------- verplaatsen / log ----------
def log_rows():
    if not os.path.exists(LOG):
        return []
    return list(csv.DictReader(open(LOG, encoding='utf-8-sig'), delimiter=';'))


def write_log(rows):
    with veilig(LOG, newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['run', 'tijd', 'oud pad', 'nieuw pad', 'reden'], delimiter=';')
        w.writeheader()
        w.writerows(rows)


def undo(run=None):
    log = log_rows()
    if not log:
        print('leeg log')
        return
    # rows the app already moved back (an undo-<run> row from their new path); a half-undone run keeps the rest
    al_terug = {(r['run'][len('undo-'):], r['oud pad']) for r in log if r['run'].startswith('undo-')}
    open_ = lambda r: not r['run'].startswith('undo-') and (r['run'], r['nieuw pad']) not in al_terug
    if not run:
        kandidaten = [r['run'] for r in log if open_(r)]
        if not kandidaten:
            print('niets om terug te zetten'); return
        run = kandidaten[-1]
    todo = [r for r in log if r['run'] == run and (run.startswith('undo-') or open_(r))]   # named undo- run: redo it
    if not todo:
        print(f'run {run}: niets meer terug te zetten (onbekend of al teruggezet)'); return
    done, n = set(), 0
    for r in reversed(todo):
        src = os.path.join(ROOT, r['nieuw pad'])
        dst = os.path.join(ROOT, r['oud pad'])
        if r['reden'] == 'lege map':
            os.makedirs(dst, exist_ok=True)
            done.add(id(r))
            continue
        if not os.path.exists(src):
            print('niet gevonden', r['nieuw pad'])
            continue
        if os.path.exists(dst):
            print('bestaat al', r['oud pad'])
            continue
        os.makedirs(os.path.dirname(dst) or ROOT, exist_ok=True)
        for poging in range(3):
            try:
                os.rename(src, dst)
                done.add(id(r))
                n += 1
                break
            except OSError as e:
                if poging == 2:
                    print('MISLUKT', r['nieuw pad'], e)
                time.sleep(1)
    write_log([r for r in log if id(r) not in done])
    left = len(todo) - len(done)
    print(f'{n} bestanden teruggezet (run {run})' + (f' - {left} niet gelukt, staan nog in het log' if left else ''))


def runs():
    for k, v in collections.Counter(r['run'] for r in log_rows()).items():
        print(k, v)


def mappen():
    for code, (path, tiers) in genres().items():
        print(f'{code:16s} {path}' + (f'   [{" | ".join(tiers)}]' if tiers else ''))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'analyse':
        analyse()
    elif cmd == 'leer':
        leer()
    elif cmd == 'mappen':
        mappen()
    elif cmd == 'undo':
        undo(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == 'runs':
        runs()
    else:
        print(__doc__)

#!/usr/bin/env python3
"""DJ-inbox sorteerder, versie 2 (4 dec 2026). Twee meningen: naam/kennis (Claude) + geluid (musicnn + Discogs-EffNet).

Gebruik (vanuit device_bash, in deze map):
  python3 sorteer.py mappen                 -> toont de genre-codes (gelezen van schijf)
  python3 sorteer.py analyse                -> analyseert '00 Inbox' (herhalen tot KLAAR)
  python3 sorteer.py verplaats keuzes.csv   -> verplaatst; keuzes.csv: pad;genre-code
  python3 sorteer.py verplaats keuzes.csv --proef   -> toont alleen wat er zou gebeuren
  python3 sorteer.py leer                   -> vingerafdrukken bibliotheek bijwerken (herhalen tot KLAAR)
  python3 sorteer.py undo [run-id]          -> zet een run terug (standaard de laatste)
  python3 sorteer.py runs                   -> toont alle runs in het log
  python3 sorteer.py ronde <genre> [n] [--proef] -> genre-ronde: ~n kopieen uit een genre naar _Luisteren
  python3 sorteer.py kaart                  -> _Luisteren/_kaart.json opnieuw maken (kaart voor de app)
  python3 sorteer.py luister [--proef]      -> verwerkt _Luisteren/training_antwoorden.csv (uit de app):
                                               originelen naar hun map, training-kopieen gewist,
                                               V (verwijderen) -> '_Verwijderen (mag weg)', niets gewist

Genre-code = nummer van de map ('03', '07b', '14'), voor 01 '01-Feest', '01-Meezingers', '01-Remixes',
'X' = nakijken, of een volledige nieuwe mapnaam ('15 Dubstep').

Regel: valt de keuze van Claude binnen de 2 beste gokken van het geluidsmodel (of kans >= 20%),
dan verplaatsen; het energieniveau kiest het geluidsmodel (geleerd uit de huidige mappen).
Anders -> '00 Inbox/_Luisteren' met beide meningen in het log en een rij in _training.csv,
zodat de track in de app dj-active-labeler verschijnt.
Het model leert van de huidige mappen: verplaats je zelf iets, dan telt dat bij de volgende 'leer'/'analyse'.
"""
import os, sys, csv, json, re, subprocess, datetime, collections, time
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
INBOX = os.path.join(ROOT, '00 Inbox')
NAKIJKEN = '00 Inbox/_Luisteren'      # alles wat Vincent moet beluisteren (nakijken + training)
LUISTER_CSV = '_training.csv'
MENS = os.path.join(HERE, 'menselijke_labels.csv')   # tracks waarvan Vincent zelf genre/energie koos
NIET_TRAINEN = {'DULCI'}   # subfolders shown in the app/map but never trained on (a friend's messy remixes)
MENS_GEWICHT = 5      # telt zoveel keer zwaarder bij het leren
MENS_ALLEEN = 20      # vanaf zoveel eigen energie-labels in een genre: energie enkel op Vincents labels
ANTWOORD_CSV = 'training_antwoorden.csv'
VERWIJDEREN = '_Verwijderen (mag weg)'  # V in de app: apart gezet, nooit gewist
LOG = os.path.join(ROOT, '_verplaatslog.csv')
FP_DIR = os.path.join(HERE, 'fingerprints')
LIB_FP = os.path.join(FP_DIR, 'bibliotheek.npz')
INBOX_FP = os.path.join(FP_DIR, 'inbox.npz')
ANALYSE = os.path.join(HERE, 'inbox_analyse.csv')
AUDIO = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aiff', '.aif'}
BUDGET = 140          # seconden per aanroep (device_bash stopt na 180 s)
WORKERS = 1
DIM = 2006 + 1280 + 400   # musicnn (MSD+MTT) + EffNet-embedding + 400 Discogs-stijlen


# ---------- installatie ----------
def ensure_libs():
    try:
        import musicnn, librosa, sklearn, tensorflow  # noqa: F401
    except ImportError:
        pip = [sys.executable, '-m', 'pip', 'install', '-q', '--user']
        subprocess.run(pip + ['tensorflow-cpu==2.15.*', 'librosa', 'scikit-learn', 'soundfile'], check=True)
        subprocess.run(pip + ['--no-deps', 'musicnn'], check=True)
    try:
        import essentia  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--user', 'essentia-tensorflow'], check=True)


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
    n = re.sub(r'^\[\d{1,3}\]\s*', '', n)
    n = re.sub(r'^\d{1,2}-\d{1,3}\s+', '', n)
    n = re.sub(r'^(.+?) - .+? \d{1,3} - (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) -\d+- (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) - [^-]+? - \d{1,3} - (.+)$', r'\1 - \2', n)
    n = re.sub(r'^(.+?) - .+? CD \(\w\) - \d+ - (.+)$', r'\1 - \2', n)
    # 'Artist - EP Name - 01 Title'; on a VA release the rest is 'Artist - Title' itself
    n = re.sub(r'^(.+?) - [^-]+? - \d{2,3}\s+(?=\D)(.+)$',  # 2+ digits: not '- 2 Step Mix'
               lambda m: m.group(2) if ' - ' in m.group(2) else m.group(1) + ' - ' + m.group(2), n)
    n = re.sub(r'\s*\[[^\]\s]*[A-Z]{2,}\d{2,}[^\]\s]*\]', '', n)  # catalogue number '[†DK011†]'
    n = re.sub(r'-\d{3}k$', '', n)  # '-320k'
    for p in [r'\[\s*free[^\]]*\]', r'\[spotify-downloader\.com\]', r'-?\s*www\.[^\s]+',
              r'official (lyrics )?(video|audio)', r'lyrics video', r'\s\(\d\)$', r'\[out now\]',
              r' - HD', r'_FINAL_MASTERED']:
        n = re.sub(p, '', n, flags=re.I)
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
    import multiprocessing as mp
    t0, n = time.time(), 0
    if todo:
        if WORKERS <= 1:                    # stabieler: alles in één proces (meerdere TF-processen liepen vast)
            _init()
            results = map(_fingerprint, todo)
            pool = None
        else:
            pool = mp.Pool(WORKERS, initializer=_init)
            results = pool.imap_unordered(_fingerprint, todo)
        for rel, vec, meta, err in results:
            n += 1
            if vec is not None:
                store[rel] = vec
            else:
                print('probleem:', rel, '-', err)
            if on_meta:
                on_meta(rel, meta, vec is not None)
            if time.time() - t0 > BUDGET:
                break
        if pool:
            pool.terminate()
    _save(store, fp)
    return len(todo) - n


def leer(quiet=False):
    """bibliotheek-vingerafdrukken in lijn brengen met de mappen; verplaatste bestanden opnieuw koppelen"""
    ensure_libs()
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
    nieuw = {}
    for r in log_rows():
        nieuw[r['oud pad']] = r['nieuw pad']
    out, gewijzigd = set(), False
    for r in rows:
        p, n = r['pad'], 0
        while not os.path.exists(os.path.join(ROOT, p)) and p in nieuw and n < 20:
            p = nieuw[p]; n += 1
        if p != r['pad']:
            r['pad'] = p; gewijzigd = True
        if os.path.exists(os.path.join(ROOT, p)):
            out.add(p)
    if gewijzigd:
        _mens_write(rows)
    return out


def _mens_write(rows):
    # one row per pad (the oldest): following moves can make two old rows point at the same new pad
    seen = set(); rows = [r for r in rows if not (r['pad'] in seen or seen.add(r['pad']))]
    with open(MENS, 'w', newline='', encoding='utf-8-sig') as f:   # closed: it is read again in the same run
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
    ensure_libs()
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
def target(d, name):
    t = os.path.join(d, name)
    n, x = os.path.splitext(name)
    i = 2
    while os.path.exists(os.path.join(ROOT, t)):
        t = os.path.join(d, f'{n} ({i}){x}')
        i += 1
    return t


def log_rows():
    if not os.path.exists(LOG):
        return []
    return list(csv.DictReader(open(LOG, encoding='utf-8-sig'), delimiter=';'))


def write_log(rows):
    w = csv.DictWriter(open(LOG, 'w', newline='', encoding='utf-8-sig'),
                       fieldnames=['run', 'tijd', 'oud pad', 'nieuw pad', 'reden'], delimiter=';')
    w.writeheader()
    w.writerows(rows)



# ---------- _Luisteren: één map voor nakijken + training (app dj-active-labeler) ----------
LUISTER_VELDEN = ['code', 'bestand', 'nu_genre', 'nu_energie', 'model_genre', 'model_energie', 'origineel', 'reden']


def _lrows():
    f = os.path.join(ROOT, NAKIJKEN, LUISTER_CSV)
    if not os.path.exists(f):
        return []
    return list(csv.DictReader(open(f, encoding='utf-8-sig'), delimiter=';'))


def _lwrite(rows):
    os.makedirs(os.path.join(ROOT, NAKIJKEN), exist_ok=True)
    w = csv.DictWriter(open(os.path.join(ROOT, NAKIJKEN, LUISTER_CSV), 'w', newline='', encoding='utf-8-sig'),
                       fieldnames=LUISTER_VELDEN, delimiter=';', extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)


def luister_rij(rel, nu_genre='', nu_energie='', model_genre='', model_energie='', reden='', origineel='',
                prefix='N'):
    """Zet een bestand dat al in _Luisteren staat in _training.csv, met een code voor de naam
    (N01 = nakijken, G/E = training-kopie). Geeft het nieuwe pad terug."""
    rows = _lrows()
    nrs = [int(m.group(1)) for r in rows for m in [re.match(prefix + r'(\d+)$', r['code'])] if m]
    code = f'{prefix}{(max(nrs) + 1 if nrs else 1):02d}'
    d, f = os.path.split(rel)
    nieuw = target(d, f'{code} {f}')
    os.rename(os.path.join(ROOT, rel), os.path.join(ROOT, nieuw))
    rows.append({'code': code, 'bestand': os.path.relpath(nieuw, NAKIJKEN).replace(os.sep, '/'),
                 'nu_genre': nu_genre, 'nu_energie': nu_energie, 'model_genre': model_genre,
                 'model_energie': model_energie, 'origineel': origineel, 'reden': reden})
    _lwrite(rows)
    return nieuw


def _tier_dir(genre, energie):
    full = os.path.join(ROOT, genre)
    if not os.path.isdir(full):
        return genre                                     # nieuwe map
    tiers = sorted(d for d in os.listdir(full) if os.path.isdir(os.path.join(full, d)) and re.match(r'^\d', d))
    if not tiers:
        return genre
    e = int(energie) if str(energie).strip().isdigit() else (len(tiers) + 1) // 2
    hit = [t for t in tiers if t.startswith(str(e))]
    return genre + '/' + (hit[0] if hit else (tiers[-1] if e > len(tiers) else tiers[0]))


def luister(proef=False):
    """Verwerkt de antwoorden uit de app. Originelen (nakijken) gaan naar hun map; bij training-kopieën
    gaat het origineel in de bibliotheek naar de nieuwe plek en wordt de kopie gewist
    (lukt wissen niet: naar _Dubbels (mag weg))."""
    af = os.path.join(ROOT, NAKIJKEN, ANTWOORD_CSV)
    if not os.path.exists(af):
        print('Geen', ANTWOORD_CSV, 'in', NAKIJKEN); return
    info = {r['code']: r for r in _lrows()}
    ans = list(csv.DictReader(open(af, encoding='utf-8-sig'), delimiter=';'))
    run = datetime.datetime.now().strftime('luister-%Y%m%d-%H%M%S')
    log = log_rows(); klaar = set(); stats = collections.Counter(); bevestigd = []
    now = lambda: datetime.datetime.now().isoformat(timespec='seconds')
    for a in ans:
        code, genre = a['code'], (a.get('genre') or '').strip()
        if not genre or genre.upper().startswith('X'):
            print('blijft (geen keuze):', code); continue
        r = info.get(code, {})
        kopie = os.path.join(NAKIJKEN, r.get('bestand') or a['bestand'])
        orig = r.get('origineel', '')
        bron = orig or kopie
        if not os.path.exists(os.path.join(ROOT, bron)):
            print('!! niet gevonden:', bron); continue
        weg = genre.upper() == 'V'   # V = verwijderen: alleen apart zetten, niets wissen (undo zet het terug)
        d = VERWIJDEREN if weg else _tier_dir(genre, a.get('energie', ''))
        naam = re.sub(r'^[A-Z]\d+\s+', '', os.path.basename(bron))
        if os.path.dirname(bron) == d:
            print('blijft staan:', code, bron); stats['al goed'] += 1
            if not proef:
                bevestigd.append(bron)
        else:
            t = target(d, naam)
            print(f'{code}: {bron} -> {t}')
            stats[d.split('/')[0]] += 1
            if not proef:
                os.makedirs(os.path.join(ROOT, d), exist_ok=True)
                os.rename(os.path.join(ROOT, bron), os.path.join(ROOT, t))
                log.append({'run': run, 'tijd': now(), 'oud pad': bron, 'nieuw pad': t,
                            'reden': (f"app {code}: V (verwijderen)" if weg else f"app {code}: {genre} niveau {a.get('energie', '')}") +
                                     (f" - {a['opmerking']}" if a.get('opmerking') else '')})
        if orig and not proef and os.path.exists(os.path.join(ROOT, kopie)):
            try:
                os.remove(os.path.join(ROOT, kopie)); stats['kopie gewist'] += 1
            except OSError:
                t = target('_Dubbels (mag weg)/training-kopieën', os.path.basename(kopie))
                os.makedirs(os.path.join(ROOT, os.path.dirname(t)), exist_ok=True)
                os.rename(os.path.join(ROOT, kopie), os.path.join(ROOT, t))
                log.append({'run': run, 'tijd': now(), 'oud pad': kopie, 'nieuw pad': t,
                            'reden': f'training-kopie {code} (wissen niet toegestaan)'})
                stats['kopie naar _Dubbels'] += 1
        klaar.add(code)
    if proef:
        print('PROEF - niets verplaatst.', dict(stats)); return
    write_log(log)
    mens_toevoegen([r['nieuw pad'] for r in log if r['run'] == run and r['reden'].startswith('app ')] + bevestigd,
                   'app ' + run)
    _lwrite([r for c, r in info.items() if c not in klaar])
    os.rename(af, os.path.join(HERE, f'antwoorden-{run}.csv'))
    kaart()
    print('run', run, dict(stats), '- nog in _Luisteren:', len(info) - len(klaar & set(info)))


def ronde(code, n=40, proef=False):
    """Genre-ronde: ~n KOPIEËN van tracks uit één genre naar _Luisteren, gespreid over de huidige
    energieniveaus, met 'nu' (huidige map/niveau) en 'model' (gok van het model). Tracks die Vincent al
    zelf labelde of die al in _Luisteren staan worden overgeslagen."""
    import random, shutil
    G, gm, tm = _model()
    k = resolve(code, G)
    if k not in G:
        print('onbekend genre:', code, '- kies uit:', ', '.join(G)); return
    lib = _load(LIB_FP); mens = mens_labels()
    al = {r.get('origineel') for r in _lrows()}
    kand = collections.defaultdict(list)
    for p in lib:
        g, t = label(p, G)
        if g == k and p not in mens and p not in al and os.path.exists(os.path.join(ROOT, p)):
            kand[t].append(p)
    rnd = random.Random(datetime.date.today().isoformat() + k)
    niveaus = sorted(kand); per = max(1, n // max(1, len(niveaus)))
    keuze = []
    for t in niveaus:
        rnd.shuffle(kand[t]); keuze += kand[t][:per]
    rest = [p for t in niveaus for p in kand[t][per:]]; rnd.shuffle(rest)
    keuze += rest[:max(0, n - len(keuze))]
    print(f'genre-ronde {k}: {len(keuze)} tracks', {t: sum(1 for p in keuze if label(p, G)[1] == t) for t in niveaus})
    if proef:
        return
    os.makedirs(os.path.join(ROOT, NAKIJKEN), exist_ok=True)
    for p in sorted(keuze):
        vec = lib[p]; pr, top = guess(vec, G, gm, tm); t_nu = label(p, G)[1]
        kopie = target(NAKIJKEN, os.path.basename(p))
        shutil.copy2(os.path.join(ROOT, p), os.path.join(ROOT, kopie))
        luister_rij(kopie, nu_genre=G[k][0], nu_energie=t_nu[:1], model_genre=G[top[0]][0],
                    model_energie=(tier_for(top[0], vec, G, tm) or '')[:1],
                    reden=f'genre-ronde {k} (model {pr.get(k, 0):.0%} {k})', origineel=p, prefix='T')
    kaart()
    print('klaar: open _Luisteren in de app')


KAART_JSON = '_kaart.json'


def kaart():
    """Schrijft _Luisteren/_kaart.json voor de app: een 2D-kaart van de bibliotheek (t-SNE van de
    vingerafdrukken), met per track in _Luisteren zijn plek op de kaart, de 5 meest gelijkende tracks
    uit de bibliotheek en de kansen van het model voor genre en energie. Ruimt ook rijen op van
    bestanden die niet meer bestaan."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    rows = [r for r in _lrows() if os.path.exists(os.path.join(ROOT, NAKIJKEN, r['bestand']))]
    _lwrite(rows)
    uit = os.path.join(ROOT, NAKIJKEN, KAART_JSON)
    if not rows:
        if os.path.exists(uit):
            os.remove(uit)
        print('kaart: _Luisteren is leeg'); return
    G, gm, tm = _model()
    lib = _load(LIB_FP); inb = _load(INBOX_FP)
    L = [(p, *label(p, G)) for p in lib]
    L = [(p, g, t) for p, g, t in L if g in G and not g.startswith('11')]
    terug = {r['nieuw pad']: r['oud pad'] for r in log_rows()}
    vecs = {}
    for r in rows:
        if r.get('origineel') and r['origineel'] in lib:
            vecs[r['code']] = lib[r['origineel']]; continue
        naam = re.sub(r'^[A-Z]\d+\s+', '', os.path.basename(r['bestand']))
        bron = terug.get(f'{NAKIJKEN}/{naam}')
        if bron in inb:
            vecs[r['code']] = inb[bron]; continue
        _init(); res = _fingerprint(f"{NAKIJKEN}/{r['bestand']}")
        if res[1] is not None:
            vecs[r['code']] = res[1]
    codes = [c for c in vecs]
    X = np.stack([lib[p] for p, _, _ in L] + [vecs[c] for c in codes])
    Z = StandardScaler().fit_transform(X)
    Zp = PCA(50, random_state=0).fit_transform(Z)
    xy = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(Zp)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * 100
    nb = len(L)
    Zn = Zp / np.linalg.norm(Zp, axis=1, keepdims=True)
    naam = lambda p: os.path.splitext(os.path.basename(p))[0]
    out = {'gemaakt': datetime.datetime.now().isoformat(timespec='seconds'),
           'genres': {k: v[0] for k, v in G.items()},
           'bibliotheek': [[round(float(xy[i, 0]), 1), round(float(xy[i, 1]), 1), g, t[:1], naam(p)]
                           for i, (p, g, t) in enumerate(L)],
           'luister': {}}
    for j, c in enumerate(codes):
        i = nb + j; v = vecs[c]
        pr, top = guess(v, G, gm, tm)
        sim = Zn[:nb] @ Zn[i]
        zelf = next((r.get('origineel') for r in rows if r['code'] == c), '')
        buren = [[naam(L[k][0]), L[k][1], L[k][2][:1], round(float(sim[k]), 3)]
                 for k in np.argsort(-sim) if L[k][0] != zelf][:5]
        energie = {}
        for g in dict.fromkeys(top[:2]):
            if g in tm:
                energie[g] = [[str(t)[:1], round(float(q), 3)] for t, q in zip(tm[g].classes_, tm[g].predict_proba(v[None])[0])]
        out['luister'][c] = {'x': round(float(xy[i, 0]), 1), 'y': round(float(xy[i, 1]), 1),
                             'genre_kans': [[g, round(float(pr[g]), 3)] for g in top[:3]],
                             'energie_kans': energie, 'buren': buren}
    json.dump(out, open(uit, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'kaart: {nb} bibliotheek-tracks, {len(codes)} in _Luisteren -> {NAKIJKEN}/{KAART_JSON}')

def verplaats(keuzefile, proef=False):
    an = {r['pad']: r for r in csv.DictReader(open(ANALYSE, encoding='utf-8'))}
    inb = _load(INBOX_FP)
    lib = _load(LIB_FP)
    G, gm, tm = _model()
    run = datetime.datetime.now().strftime('inbox-%Y%m%d-%H%M%S')
    log = log_rows()
    stats = collections.Counter()
    for row in csv.reader(open(keuzefile, encoding='utf-8'), delimiter=';'):
        if not row or row[0] == 'pad':
            continue
        p, keuze = row[0], row[1].strip()
        a = an.get(p)
        if not a or not os.path.exists(os.path.join(ROOT, p)):
            print('overgeslagen (niet in analyse of niet gevonden):', p)
            continue
        g = resolve(keuze, G)
        vec = inb.get(p)
        reden = []
        if a.get('dubbel_van'):
            dest, reden = '_Dubbels (mag weg)', ['dubbel van ' + a['dubbel_van']]
        elif g == 'X':
            dest, reden = NAKIJKEN, ['Claude twijfelt'] + ([f"geluid: {a['geluid_1']} ({a['kans_1']})"] if vec is not None else [])
        elif g is None:
            dest, reden = keuze, ['nieuwe map ' + keuze]
        elif vec is None:
            dest = G[g][0] + ('/' + G[g][1][len(G[g][1]) // 2] if G[g][1] else '')
            reden = [f'genre {g} (geen geluidsanalyse mogelijk, middelste energie)']
        else:
            pr, top = guess(vec, G, gm, tm)
            if g in top[:2] or pr.get(g, 0) >= 0.20:
                t = tier_for(g, vec, G, tm)
                dest = G[g][0] + ('/' + t if t else '')
                wie = 'eens' if g == top[0] else f'geluid 2e keus, 1e: {top[0]} ({pr[top[0]]:.2f})'
                reden = [f'genre {g}: {wie} ({pr.get(g, 0):.2f})'] + ([f'energie {t}'] if t else [])
            else:
                dest = NAKIJKEN
                reden = [f'oneens - Claude: {g}, geluid: {top[0]} ({pr[top[0]]:.2f}) / {top[1]} ({pr[top[1]]:.2f})']
        if a.get('kbps') and str(a['kbps']).isdigit() and int(a['kbps']) < 200 and p.lower().endswith('.mp3'):
            reden.append(f"lage kwaliteit {a['kbps']} kbps")
        stats[dest.split('/')[0] if dest != NAKIJKEN else 'Nakijken'] += 1
        t = target(dest, clean(os.path.basename(p), a.get('artiest', '')))
        print(f'{p}  ->  {t}   ({"; ".join(reden)})')
        if proef:
            continue
        os.makedirs(os.path.join(ROOT, dest), exist_ok=True)
        try:
            os.rename(os.path.join(ROOT, p), os.path.join(ROOT, t))
        except OSError as e:
            print('NIET VERPLAATST (staat misschien open in een speler/Rekordbox):', p, '-', e)
            continue
        if vec is not None and not t.startswith(('_', '00')):
            lib[t] = vec                                  # meteen deel van de bibliotheek
        if dest == NAKIJKEN:
            ng = G[g][0] if g in G else (keuze if g not in (None, 'X') else '')
            mg = mt = nt = ''
            if vec is not None:
                pr2, top2 = guess(vec, G, gm, tm)
                mg = G[top2[0]][0]
                mt = (tier_for(top2[0], vec, G, tm) or '')[:1]
                nt = (tier_for(g, vec, G, tm) or '')[:1] if g in G else ''
            t = luister_rij(t, ng, nt, mg, mt, '; '.join(reden))
        log.append({'run': run, 'tijd': datetime.datetime.now().isoformat(timespec='seconds'),
                    'oud pad': p, 'nieuw pad': t, 'reden': '; '.join(reden)})
        write_log(log)
    if proef:
        print('PROEF - niets verplaatst.', dict(stats))
        return
    _save(lib, LIB_FP)
    if stats.get('Nakijken'):
        kaart()
    # niet-audio en lege submappen uit de inbox opruimen (verplaatsen, niet wissen)
    for dp, dn, fs in list(os.walk(INBOX)):
        if _skip_inbox(dp):
            continue
        for f in fs:
            if os.path.splitext(f)[1].lower() in AUDIO:
                continue
            src = os.path.relpath(os.path.join(dp, f), ROOT)
            t = target(os.path.join('_Niet-muziek', 'inbox-extra', os.path.relpath(dp, INBOX)), f)
            os.makedirs(os.path.join(ROOT, os.path.dirname(t)), exist_ok=True)
            os.rename(os.path.join(ROOT, src), os.path.join(ROOT, t))
            log.append({'run': run, 'tijd': datetime.datetime.now().isoformat(timespec='seconds'),
                        'oud pad': src, 'nieuw pad': t, 'reden': 'geen muziek'})
    for d in os.listdir(INBOX):
        full = os.path.join(INBOX, d)
        if os.path.isdir(full) and not d.startswith('_') and not any(fs for _, _, fs in os.walk(full)):
            t = target(os.path.join('_Niet-muziek', '_lege oude mappen'), d)
            os.makedirs(os.path.join(ROOT, os.path.dirname(t)), exist_ok=True)
            os.rename(full, os.path.join(ROOT, t))
            log.append({'run': run, 'tijd': datetime.datetime.now().isoformat(timespec='seconds'),
                        'oud pad': os.path.relpath(full, ROOT), 'nieuw pad': t, 'reden': 'lege map'})
    write_log(log)
    print(f'{sum(stats.values())} verwerkt {dict(stats)}. Run-id: {run}')


def undo(run=None):
    log = log_rows()
    if not log:
        print('leeg log')
        return
    if not run:
        # laatste run die zelf geen undo is en die nog niet door de app is teruggezet
        al_terug = {r['run'][len('undo-'):] for r in log if r['run'].startswith('undo-')}
        kandidaten = [r['run'] for r in log if not r['run'].startswith('undo-') and r['run'] not in al_terug]
        if not kandidaten:
            print('niets om terug te zetten'); return
        run = kandidaten[-1]
    elif any(r['run'] == 'undo-' + run for r in log):
        print(f'run {run} is al teruggezet in de app (undo-{run}) - niets gedaan'); return
    todo = [r for r in log if r['run'] == run]
    done, n = set(), 0
    for i, r in reversed(list(enumerate(todo))):
        src = os.path.join(ROOT, r['nieuw pad'])
        dst = os.path.join(ROOT, r['oud pad'])
        if r['reden'] == 'lege map':
            os.makedirs(dst, exist_ok=True)
            done.add(i)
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
                done.add(i)
                n += 1
                break
            except OSError as e:
                if poging == 2:
                    print('MISLUKT', r['nieuw pad'], e)
                time.sleep(1)
    keep = [r for r in log if r['run'] != run] + [r for i, r in enumerate(todo) if i not in done]
    write_log(keep)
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
    elif cmd == 'verplaats':
        verplaats(sys.argv[2], proef='--proef' in sys.argv)
    elif cmd == 'leer':
        leer()
    elif cmd == 'mappen':
        mappen()
    elif cmd == 'undo':
        undo(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == 'ronde':
        ronde(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 40,
              proef='--proef' in sys.argv)
    elif cmd == 'kaart':
        kaart()
    elif cmd == 'luister':
        luister(proef='--proef' in sys.argv)
    elif cmd == 'runs':
        runs()
    else:
        print(__doc__)

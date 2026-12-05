"""Data voor de app dj-active-labeler (Explorer / Trainer / Inbox). Verplaatst NOOIT iets.
  python3 appdata.py maak [keuzes.csv]
    -> <USB>/_app/bibliotheek.json  (alle tracks: map, genre/niveau, BPM, duur, eigen label,
                                     modelkansen, twijfel, 5 buren)
    -> <USB>/_app/inbox.json        (nieuwe tracks uit inbox_analyse.csv + voorstel)
  keuzes.csv (pad;genre) = Claudes genrekeuze op naam/kennis per inboxtrack. Het voorstel in de app is
  dat genre + het energieniveau van het geluidsmodel. Zonder keuzes.csv: genre van het geluidsmodel."""
import os, sys, csv, json, re, subprocess, datetime, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import sorteer as S
APP = os.path.join(S.ROOT, '_app')
DUUR = os.path.join(S.FP_DIR, 'duur.json')
TAGS = os.path.join(S.FP_DIR, 'tags.json')


def _terug():
    t = {}
    for r in S.log_rows():
        t[r['nieuw pad']] = r['oud pad']
    return t


def _zoek(d, p, terug):
    n = 0
    while p not in d and p in terug and n < 30:
        p = terug[p]; n += 1
    return d.get(p)


def _duur(paths):
    c = json.load(open(DUUR)) if os.path.exists(DUUR) else {}
    for p in paths:
        if p not in c:
            try:
                o = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                                    os.path.join(S.ROOT, p)], capture_output=True, text=True, timeout=20).stdout
                c[p] = round(float(o.strip()) / 60, 1)
            except Exception:
                c[p] = None
    json.dump(c, open(DUUR, 'w'))
    return c



def _tags(paths):
    """artiest/titel uit de bestandstags (ffprobe), gecachet in fingerprints/tags.json."""
    c = json.load(open(TAGS, encoding='utf-8')) if os.path.exists(TAGS) else {}
    nieuw = 0
    for p in paths:
        if p in c:
            continue
        try:
            o = subprocess.run(['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_entries', 'format_tags',
                                os.path.join(S.ROOT, p)], capture_output=True, text=True, timeout=20).stdout
            t = {k.lower(): v for k, v in (json.loads(o).get('format', {}).get('tags') or {}).items()}
            c[p] = {'artiest': (t.get('artist') or '').strip(), 'titel': (t.get('title') or '').strip()}
        except Exception:
            c[p] = {'artiest': '', 'titel': ''}
        nieuw += 1
    if nieuw:
        json.dump(c, open(TAGS, 'w', encoding='utf-8'), ensure_ascii=False)
    return c

def _niveau_kans(g, v, tm):
    if g not in tm:
        return []
    return [[str(t)[:1], round(float(q), 3)] for t, q in zip(tm[g].classes_, tm[g].predict_proba(v[None])[0])]



def naam_voorstel(pad, artiest, titel):
    """Nette bestandsnaam. Scene-namen (01-artiest-titel, nummers vooraan, geen ' - ') -> uit de tags
    'Artiest - Titel' als die er zijn; anders clean() uit sorteer.py. Daarna key/BPM-resten weg."""
    base = os.path.basename(pad); stem, ext = os.path.splitext(base)
    scene = (' - ' not in stem) or bool(re.match(r'^\s*\d', stem)) or bool(re.search(r'\b\d{1,2}[AB]\b', stem))
    if scene and artiest.strip() and titel.strip():
        n = f'{artiest.strip()} - {titel.strip()}'
    else:
        n = os.path.splitext(S.clean(base, artiest))[0]
    n = re.sub(r'\s+-\s+\d{1,2}[AB]\s+-\s+\d{2,3}(\.\d+)?$', '', n)      # " - 12A - 145"
    n = re.sub(r'^\d{1,2}[AB]\s+-\s+\d{2,3}\s+-\s+', '', n)              # "5B - 158 - "
    n = re.sub(r'\)\s+\d{1,2}[AB]\s+\d{2,3}$', ')', n)                         # ") 9A 133" (toonsoort + BPM)
    n = re.sub(r'\)\s+\d{2,3}(\s+\d{2,3})?$', ')', n)                          # ") 128" / ") 140 140" (BPM)
    n = re.sub(r'\)\s+\d{1,2}[AB]$', ')', n)                                    # ") 10A" (toonsoort)
    n = re.sub(r'[\\/:*?"<>|]', '', n).strip()
    return n + ext

def maak(keuzefile=None):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    while S.leer(quiet=True):            # verplaatste tracks eerst opnieuw koppelen
        pass
    G, gm, tm = S._model()
    lib = S._load(S.LIB_FP); mens = S.mens_labels(); terug = _terug()
    ef = np.load(os.path.join(S.FP_DIR, 'energie_features.npz'), allow_pickle=True)
    BPM = {p: float(v[1]) for p, v in zip(ef['paths'], ef['vecs']) if not np.isnan(v[1])}
    L = []
    for p in sorted(lib):
        if not os.path.exists(os.path.join(S.ROOT, p)):
            continue
        g, t = S.label(p, G)
        if g in G:
            L.append((p, g, t))
    # inbox
    an = list(csv.DictReader(open(S.ANALYSE, encoding='utf-8'))) if os.path.exists(S.ANALYSE) else []
    inb = S._load(S.INBOX_FP)
    an = [a for a in an if a['pad'] in inb and os.path.exists(os.path.join(S.ROOT, a['pad']))]
    keuze = {}
    if keuzefile:
        for r in csv.reader(open(keuzefile, encoding='utf-8'), delimiter=';'):
            if r and r[0] != 'pad':
                keuze[r[0]] = S.resolve(r[1].strip(), G) or r[1].strip()
    X = np.stack([lib[p] for p, _, _ in L] + [inb[a['pad']] for a in an])
    Zp = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    xy = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(Zp)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * 100
    Zn = Zp / np.linalg.norm(Zp, axis=1, keepdims=True); nb = len(L)
    duur = _duur([p for p, _, _ in L]); tags = _tags([p for p, _, _ in L])
    naam = lambda p: os.path.splitext(os.path.basename(p))[0]
    genres = {k: {'pad': v[0], 'niveaus': v[1]} for k, v in G.items()}
    tracks = []
    for i, (p, g, t) in enumerate(L):
        v = lib[p]; pr, top = S.guess(v, G, gm, tm); nk = _niveau_kans(g, v, tm)
        sim = Zn[:nb] @ Zn[i]; sim[i] = -9
        bpm = BPM.get(p) or _zoek(BPM, p, terug)
        tg = tags.get(p) or {}
        tracks.append({'id': i, 'pad': p, 'naam': naam(p), 'artiest': tg.get('artiest', ''), 'titel': tg.get('titel', ''),
                       'genre': g, 'niveau': t[:1],
                       'x': round(float(xy[i, 0]), 1), 'y': round(float(xy[i, 1]), 1),
                       'bpm': round(bpm) if bpm else None, 'duur': duur.get(p), 'eigen': p in mens,
                       'model_genre': [[k, round(float(pr[k]), 3)] for k in top[:3]], 'model_niveau': nk,
                       'twijfel': round(1 - max(q for _, q in nk), 3) if nk else round(1 - float(pr[g]), 3),
                       'buren': [int(k) for k in np.argsort(-sim)[:5]]})
    nieuw = []
    for j, a in enumerate(an):
        i = nb + j; v = inb[a['pad']]; pr, top = S.guess(v, G, gm, tm)
        g = keuze.get(a['pad']) or top[0]
        niv = (S.tier_for(g, v, G, tm) or '')[:1] if g in tm else ''   # geen energiemodel (nog geen labels) -> Vincent kiest
        sim = Zn[:nb] @ Zn[i]
        try: bpm = round(float(a['bpm'])) if a.get('bpm') else None
        except ValueError: bpm = None
        nieuw.append({'id': f'i{j + 1}', 'pad': a['pad'], 'naam': naam(a['pad']),
                      'artiest': a.get('artiest', ''), 'titel': a.get('titel', ''), 'genre_tag': a.get('genre_tag', ''),
                      'x': round(float(xy[i, 0]), 1), 'y': round(float(xy[i, 1]), 1),
                      'bpm': bpm, 'duur': float(a['duur_min']) if a.get('duur_min') else None,
                      'kbps': a.get('kbps'), 'dubbel_van': a.get('dubbel_van') or None,
                      'voorstel': {'genre': g, 'niveau': niv, 'zeker': round(float(pr.get(g, 0)), 3),
                                   'bestandsnaam': naam_voorstel(a['pad'], a.get('artiest', ''), a.get('titel', '')),
                                   'bron': 'claude-naam' if a['pad'] in keuze else 'geluid'},
                      'model_genre': [[k, round(float(pr[k]), 3)] for k in top[:3]],
                      'model_niveau': _niveau_kans(g, v, tm) if g in G else [],
                      'buren': [int(k) for k in np.argsort(-sim)[:5]]})
    os.makedirs(APP, exist_ok=True)
    nu = datetime.datetime.now().isoformat(timespec='seconds')
    json.dump({'gemaakt': nu, 'genres': genres, 'tracks': tracks}, open(os.path.join(APP, 'bibliotheek.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump({'gemaakt': nu, 'tracks': nieuw}, open(os.path.join(APP, 'inbox.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'_app/bibliotheek.json: {len(tracks)} tracks ({sum(t["eigen"] for t in tracks)} eigen labels) | _app/inbox.json: {len(nieuw)} nieuwe tracks')


if __name__ == '__main__':
    if ARGS and ARGS[0] == 'maak':
        maak(ARGS[1] if len(ARGS) > 1 else None)
    else:
        print(__doc__)

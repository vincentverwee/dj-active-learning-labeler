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
import vergelijk as V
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
    with S.veilig(DUUR) as f:
        json.dump(c, f)
    return c



def _tags(paths):
    """artiest/titel/bpm uit de bestandstags (ffprobe), gecachet in fingerprints/tags.json."""
    c = json.load(open(TAGS, encoding='utf-8')) if os.path.exists(TAGS) else {}
    nieuw = 0
    for p in paths:
        if 'bpm' in c.get(p, {}):                    # entries from before bpm was cached: probed once more
            continue
        try:
            o = subprocess.run(['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_entries', 'format_tags',
                                os.path.join(S.ROOT, p)], capture_output=True, text=True, timeout=20).stdout
            t = {k.lower(): v for k, v in (json.loads(o).get('format', {}).get('tags') or {}).items()}
            c[p] = {'artiest': (t.get('artist') or '').strip(), 'titel': (t.get('title') or '').strip(),
                    'bpm': _bpm(t.get('tbpm') or t.get('bpm'))}
        except Exception:
            c[p] = {'artiest': '', 'titel': '', 'bpm': None}
        nieuw += 1
    if nieuw:
        with S.veilig(TAGS, encoding='utf-8') as f:
            json.dump(c, f, ensure_ascii=False)
    return c


def _bpm(s):
    """BPM-tag als getal; leeg, onleesbaar of < 40 (zoals analyse) -> None"""
    try:
        return float(s) if float(s) >= 40 else None
    except (TypeError, ValueError):
        return None


assert _bpm('128.00') == 128 and _bpm('0') is None and _bpm(None) is None and _bpm('x') is None

def _niveau_kans(g, v, tm):
    if g not in tm:
        return []
    return [[str(t)[:1], round(float(q), 3)] for t, q in zip(tm[g].classes_, tm[g].predict_proba(v[None])[0])]



def naam_voorstel(pad, artiest, titel):
    """Nette bestandsnaam. Scene-namen (01-artiest-titel, nummers vooraan, geen ' - ') -> uit de tags
    'Artiest - Titel' als die er zijn; anders clean() uit sorteer.py. Daarna key/BPM-resten weg."""
    base = os.path.basename(pad); stem, ext = os.path.splitext(base)
    scene = (' - ' not in stem) or bool(re.match(r'^\s*\d', stem)) or bool(re.search(r'\b\d{1,2}[AB]\b', stem))
    t = re.sub(r'^\d{1,3}\s*[-.]\s+', '', titel.strip())
    if ' - ' in t and ((scene and t != titel.strip()) or artiest.strip().lower() in ('various artists', 'va')):
        # compilation tags: artist = album/VA, title = '07 - Artist - Title'; the file name says which part is the artist
        x, y = t.split(' - ', 1)
        n = f'{y} - {x}' if os.path.splitext(S.clean(base))[0].lower().startswith(y.lower() + ' - ') else t
    elif scene and artiest.strip() and titel.strip():
        n = f'{artiest.strip()} - {titel.strip()}'
    else:
        n = os.path.splitext(S.clean(base, artiest))[0]
    a = artiest.strip()
    if a and n.lower().endswith(' - ' + a.lower()) and not n.lower().startswith(a.lower()):   # 'Title - Artist'
        n = a + ' - ' + n[:-len(a) - 3]
    n = re.sub(r'\s+/\s+', ' + ', n)                                           # mix segment 'Roses / Children' ('/' can't be in a file name)
    n = re.sub(r'\s+-\s+\d{1,2}[AB]\s+-\s+\d{2,3}(\.\d+)?$', '', n)      # " - 12A - 145"
    n = re.sub(r'^\d{1,2}[AB]\s+-\s+\d{2,3}\s+-\s+', '', n)              # "5B - 158 - "
    n = re.sub(r'\)\s+\d{1,2}[AB]\s+\d{2,3}$', ')', n)                         # ") 9A 133" (toonsoort + BPM)
    n = re.sub(r'\)\s+\d{2,3}(\s+\d{2,3})?$', ')', n)                          # ") 128" / ") 140 140" (BPM)
    n = re.sub(r'\)\s+\d{1,2}[AB]$', ')', n)                                    # ") 10A" (toonsoort)
    n = re.sub(r'[\\/:*?"<>|]', '', n).strip()
    return n + ext

assert naam_voorstel('00 Inbox/22. X.mp3', 'De-Phazz & Robert Miles', 'Roses / Children (Dream Version)') == 'De-Phazz & Robert Miles - Roses + Children (Dream Version).mp3'
assert naam_voorstel('00 Inbox/05 - Krust - Warhead.mp3', 'DnB Arena Classics', '05 - Krust - Warhead') == 'Krust - Warhead.mp3'
assert naam_voorstel('00 Inbox/09. Peshay - Miles From Home.mp3', 'Various Artists', 'Miles From Home - Peshay') == 'Peshay - Miles From Home.mp3'
assert naam_voorstel('00 Inbox/Track 04 - Various Artists - PFM - One & Only.mp3', 'Various Artists', 'PFM - One & Only') == 'PFM - One & Only.mp3'
assert naam_voorstel('00 Inbox/22. Blame - Music Takes You - Original Mix.mp3', 'Blame', 'Music Takes You - Original Mix') == 'Blame - Music Takes You - Original Mix.mp3'
assert naam_voorstel('00 Inbox/Song (Mix) - Kerri Chandler.mp3', 'Kerri Chandler', 'Song') == 'Kerri Chandler - Song (Mix).mp3'
def _top(d, n):
    return [[str(k)[:n], round(float(d[k]), 3)] for k in sorted(d, key=d.get, reverse=True)] if d else []


def _tegenstrijdig(v):
    """different genres, or two different levels in one genre (an answer without a level contradicts no level)"""
    return len({e['genre'] for e in v}) > 1 or any(len({e['niveau'] for e in v if e['genre'] == g and e['niveau']}) > 1 for g in {e['genre'] for e in v})


assert _tegenstrijdig([{'genre': '08', 'niveau': '3'}, {'genre': '01-Feest', 'niveau': '3'}])
assert _tegenstrijdig([{'genre': '08', 'niveau': '3'}, {'genre': '08', 'niveau': '2'}])
assert not _tegenstrijdig([{'genre': '09', 'niveau': ''}, {'genre': '09', 'niveau': '2'}])


def conflicten(G, paden):
    """{pad: [antwoorden]} voor tracks waar Vincents eigen antwoorden elkaar tegenspreken.
    Bronnen: app-verplaatsingen + 'besluit Vincent' in het log (niet teruggezet) en de oude antwoordbestanden.
    Eerst op pad (via het log gevolgd naar de huidige plek), anders op genormaliseerde bestandsnaam."""
    import glob, collections
    log = S.log_rows(); nieuw = {r['oud pad']: r['nieuw pad'] for r in log}
    nu = lambda p: S.volg(p, nieuw)
    terug = {r['run'][len('undo-'):] for r in log if r['run'].startswith('undo-')}
    ev = []                                   # (pad of None, naam, genre, niveau, bron, tijd)
    for r in log:
        if r['run'] in terug or not (r['reden'].startswith('app ') or r['reden'].startswith('besluit Vincent')):
            continue
        g, t = S.label(r['nieuw pad'], G)
        if g:
            ev.append((nu(r['nieuw pad']), r['nieuw pad'], g, t[:1], r['run'], r['tijd']))
    for f in sorted(glob.glob(os.path.join(S.HERE, 'training_antwoorden*.csv')) + glob.glob(os.path.join(S.HERE, 'antwoorden-*.csv'))):
        for a in csv.DictReader(open(f, encoding='utf-8-sig'), delimiter=';'):
            g = S.resolve(a.get('genre') or '', G)
            if g in G:                        # X, V and unknown genres are no label
                ev.append((None, re.sub(r'^[A-Z]\d+\s+', '', a.get('bestand') or ''), g, (a.get('energie') or '').strip()[:1],
                           os.path.basename(f), a.get('tijd', '')))
    per = collections.defaultdict(list)
    for pad, naam, g, t, bron, tijd in ev:
        per[pad or ('naam', S.norm(naam))].append({'genre': g, 'niveau': t, 'bron': bron, 'tijd': tijd})
    out = {}
    for p in paden:                           # path answers + name answers that had no path left
        v = sorted(per.get(p, []) + per.get(('naam', S.norm(p)), []), key=lambda e: e['tijd'])
        if _tegenstrijdig(v):
            out[p] = v
    return out


def maak(keuzefile=None):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    print('[1/4] verplaatste tracks koppelen...', flush=True)
    while S.leer(quiet=True):            # verplaatste tracks eerst opnieuw koppelen
        pass
    print('[2/4] model trainen...', flush=True)
    G, gm, tm = S._model()
    oof = S.oof()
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
    con = conflicten(G, [p for p, _, _ in L])
    test = S.testset()
    # inbox
    an = list(csv.DictReader(open(S.ANALYSE, encoding='utf-8'))) if os.path.exists(S.ANALYSE) else []
    inb = S._load(S.INBOX_FP)
    an = [a for a in an if a['pad'] in inb and os.path.exists(os.path.join(S.ROOT, a['pad']))]
    keuze = {}
    if keuzefile:
        for r in csv.reader(open(keuzefile, encoding='utf-8'), delimiter=';'):
            if r and r[0] != 'pad':
                keuze[r[0]] = S.resolve(r[1].strip(), G) or r[1].strip()
    print('[3/4] Compare-scores en kaart...', flush=True)
    vg = V.run(G, L, lambda p: lib[p], oof, tm, {a['pad']: inb[a['pad']] for a in an})   # Compare mode
    X = np.stack([lib[p] for p, _, _ in L] + [inb[a['pad']] for a in an])
    Zp = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    xy = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(Zp)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)) * 100
    Zn = Zp / np.linalg.norm(Zp, axis=1, keepdims=True); nb = len(L)
    duur = _duur([p for p, _, _ in L]); tags = _tags([p for p, _, _ in L])
    naam = lambda p: os.path.splitext(os.path.basename(p))[0]
    genres = {k: {'pad': v[0], 'niveaus': v[1]} for k, v in G.items()}
    print('[4/4] app-bestanden schrijven...', flush=True)
    tracks = []
    for i, (p, g, t) in enumerate(L):
        v = lib[p]; pr, top = S.guess(v, G, gm, tm); nk = _niveau_kans(g, v, tm)
        sim = Zn[:nb] @ Zn[i]; sim[i] = -9
        tg = tags.get(p) or {}
        bpm = BPM.get(p) or _zoek(BPM, p, terug) or tg.get('bpm')   # tag: tracks energie_features.py never saw
        tracks.append({'id': i, 'pad': p, 'naam': naam(p), 'artiest': tg.get('artiest', ''), 'titel': tg.get('titel', ''),
                       'genre': g, 'niveau': t[:1],
                       'x': round(float(xy[i, 0]), 1), 'y': round(float(xy[i, 1]), 1),
                       'bpm': round(bpm) if bpm else None, 'duur': duur.get(p), 'eigen': p in mens,
                       'model_genre': [[k, round(float(pr[k]), 3)] for k in top[:3]], 'model_niveau': nk,
                       'twijfel': round(1 - max(q for _, q in nk), 3) if nk else round(1 - float(pr[g]), 3),
                       'buren': [int(k) for k in np.argsort(-sim)[:5]]})
        go, eo = oof.get(p, (None, None))
        if not g.startswith('11'):            # sets: sorted by length, not sound
            tracks[-1].update(oof_genre=_top(go, 99)[:3], oof_niveau=_top(eo, 1))
        if p in con:
            tracks[-1]['conflict'] = con[p]
        if p in vg['escore']:
            tracks[-1]['escore'] = vg['escore'][p]
        if p in test:
            tracks[-1]['test'] = True            # vaste testset: nooit getraind, niet in Compare-paren
    nieuw = []
    for j, a in enumerate(an):
        i = nb + j; v = inb[a['pad']]; pr, top = S.guess(v, G, gm, tm)
        g = keuze.get(a['pad']) or top[0]
        niv = (S.tier_for(g, v, G, tm) or '')[:1] if g in tm else ''   # geen energiemodel (nog geen labels) -> Vincent kiest
        niv = vg['inbox'].get(a['pad'], {}).get(g, niv)               # genre op score-niveaus (Compare): die wint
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
    json.dump({'gemaakt': nu, 'genres': genres, 'tracks': tracks, 'grenzen': vg['grenzen'], 'rapport': vg['rapport']}, open(os.path.join(APP, 'bibliotheek.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump({'gemaakt': nu, 'tracks': nieuw}, open(os.path.join(APP, 'inbox.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    _rapport(tracks, vg, set(test), tm)
    print(f'_app/bibliotheek.json: {len(tracks)} tracks ({sum(t["eigen"] for t in tracks)} eigen labels) | _app/inbox.json: {len(nieuw)} nieuwe tracks')


def _rapport(tracks, vg, test, tm):
    og = sum(bool(t.get('oof_genre')) for t in tracks); oe = sum(bool(t.get('oof_niveau')) for t in tracks)
    tg = [t for t in tracks if t['pad'] in test and not t['genre'].startswith('11')]
    te = [t for t in tg if t['niveau'] and t['genre'] in tm]
    print(f'OOF scores: genre {og}, energy {oe}. Without the testset these would be {og + len(tg)} and {oe + len(te)}: '
          f'the {len(test)} testset tracks are never trained on, so they get no OOF score.')
    r = vg['rapport']; pct = lambda c, k: f"{c.get(k, 0)}/{c.get('n', 0)}"
    o, s = r['testset']['oud'], r['testset']['score']
    print(f"Testset energy: old classifier exact {pct(o, 'exact')}, within one {pct(o, 'binnen1')} | "
          f"score levels exact {pct(s, 'exact')}, within one {pct(s, 'binnen1')}")
    p = r['paren_random']
    print(f"Random pairs ordered like you: old {p.get('oud', 0)}/{p.get('n_oud', 0)} | score {p.get('score', 0)}/{p.get('n_score', 0)}")
    for g, x in r['genres'].items():
        if x['n_vergelijkingen']:
            print(f"  {g}: {x['n_vergelijkingen']} comparisons, {x['n_tracks_3plus']}/{x['n_tracks']} tracks >= 3, "
                  f"OOF R2 {x.get('oof_r2', '-')}, {'ACTIVE' if x['actief'] else 'not active'}")


if __name__ == '__main__':
    if ARGS and ARGS[0] == 'maak':
        maak(ARGS[1] if len(ARGS) > 1 else None)
    else:
        print(__doc__)

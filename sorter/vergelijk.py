"""Compare mode (Trainer in de app): energie door twee tracks van hetzelfde genre te vergelijken.
vergelijkingen.csv (datum;genre;pad_a;pad_b;result;source, alleen toevoegen) -> Bradley-Terry-scores per genre
-> per genre een regressie fingerprint -> score -> niveaus via snijpunten (energie_grenzen.json).
Verplaatst NOOIT iets: de app toont de voorgestelde niveaus ("Apply levels") en verplaatst pas na bevestiging.
Aangeroepen door appdata.py maak."""
import os, csv, json, collections
import numpy as np
import sorteer as S

VERG = os.path.join(S.HERE, 'vergelijkingen.csv')
SCORES = os.path.join(S.HERE, 'energie_scores.csv')
GRENZEN = os.path.join(S.HERE, 'energie_grenzen.json')
PRIOR_SD = 2.0        # zwak: met 3-5 vergelijkingen bepalen jouw antwoorden de score (zelfde waarde in app/index.html)
MIN_VERG = 100        # een genre schakelt naar score-niveaus vanaf zoveel vergelijkingen (zonder skip) ...
MIN_TRACKS = 40       # ... en zoveel tracks met >= 3 vergelijkingen, OOF R2 > 0, en niet slechter dan de oude classifier op de testset
Y = {'A': 1.0, 'B': 0.0, 'same': 0.5}


def lees(path=None):
    """ruwe rijen in volgorde; een 'undo'-rij schrapt de laatste eerdere rij van hetzelfde paar"""
    path = path or VERG
    if not os.path.exists(path):
        return []
    out = []
    for r in csv.DictReader(open(path, encoding='utf-8-sig'), delimiter=';'):
        if r.get('result') == 'undo':
            k = next((i for i in range(len(out) - 1, -1, -1) if {out[i]['pad_a'], out[i]['pad_b']} == {r['pad_a'], r['pad_b']}), None)
            if k is not None:
                out.pop(k)
        elif r.get('result') in ('A', 'B', 'same', 'skip'):
            out.append(r)
    return out


def rows(G, path=None):
    """rijen met paden gevolgd naar de huidige plek; enkel paren die nog in hetzelfde genre zitten"""
    nieuw = {r['oud pad']: r['nieuw pad'] for r in S.log_rows()}
    out = []
    for r in lees(path):
        a, b = S.volg(r['pad_a'], nieuw), S.volg(r['pad_b'], nieuw)
        if a and b and S.label(a, G)[0] == S.label(b, G)[0] == r['genre']:
            out.append({**r, 'pad_a': a, 'pad_b': b})
    return out


def bt(pads, prior, obs, sd=PRIOR_SD):
    """Bradley-Terry met ties (same = half gewonnen), Gaussische prior N(prior, sd^2) per track, MAP via
    coördinaat-Newton tot convergentie (strikt concaaf: één oplossing, dus gelijk aan btFit in de app).
    obs: [(pad_a, pad_b, y)] met y = 1 (A meer), 0 (B meer), 0.5 (same). -> s, se, n (arrays in volgorde van pads)"""
    ix = {p: i for i, p in enumerate(pads)}
    s = np.array(prior, float).copy(); m = s.copy(); n = np.zeros(len(pads), int)
    nb = [[] for _ in pads]
    for a, b, y in obs:
        if a in ix and b in ix and a != b:
            i, j = ix[a], ix[b]; nb[i].append((j, y)); nb[j].append((i, 1 - y)); n[i] += 1; n[j] += 1
    h = np.full(len(pads), 1 / sd ** 2)
    for _ in range(200):
        big = 0.0
        for i in range(len(pads)):
            g, hh = -(s[i] - m[i]) / sd ** 2, 1 / sd ** 2
            for j, y in nb[i]:
                p = 1 / (1 + np.exp(s[j] - s[i])); g += y - p; hh += p * (1 - p)
            s[i] += g / hh; h[i] = hh; big = max(big, abs(g / hh))
        if big < 1e-9:
            break
    return s, 1 / np.sqrt(h), n


def snijpunten(scores, niveaus, folder):
    """snijpunten op de score zodat elk niveau ongeveer zoveel tracks houdt als de map nu heeft"""
    o = np.sort(np.asarray(scores, float)); cnt = collections.Counter(folder); cum = 0; out = []
    for lv in niveaus[:-1]:
        cum += cnt.get(lv, 0)
        k = min(max(cum, 1), len(o) - 1)
        out.append(float((o[k - 1] + o[k]) / 2))
    return out


def niveau(score, grenzen, niveaus):
    return niveaus[sum(score > c for c in grenzen)]


def _reg(n):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    return make_pipeline(StandardScaler(), PCA(max(1, min(12, n - 2)), random_state=0), RidgeCV(alphas=np.logspace(-2, 5, 15)))


def run(G, L, vec, oof, tm, inbox=None):
    """L: [(pad, genre, niveau)] van de bibliotheek, vec(pad) -> fingerprint, oof: S.oof(), tm: energiemodellen
    (zonder testset getraind). inbox: {pad: fingerprint}. Schrijft energie_scores.csv + energie_grenzen.json.
    -> {'escore': {pad: [score, se, n, bron]}, 'grenzen': {...}, 'rapport': {...}, 'inbox': {pad: (genre -> niveau)}}"""
    from sklearn.model_selection import KFold, cross_val_predict
    test = S.testset()
    R = rows(G)
    obs_g = collections.defaultdict(list)
    for r in R:
        if r['result'] in Y:
            obs_g[r['genre']].append((r['pad_a'], r['pad_b'], Y[r['result']]))

    def verwacht(p, g, t):        # oude energiemodel: verwacht niveau (out-of-fold waar het kan)
        ep = (oof.get(p) or (None, None))[1]
        if ep is None and g in tm:
            ep = dict(zip(tm[g].classes_, tm[g].predict_proba(vec(p)[None])[0]))
        if ep:
            return sum(int(str(k)[:1]) * q for k, q in ep.items())
        return float(t[:1]) if t else None

    escore, grenzen, rapport, regs, oofreg = {}, {}, {'genres': {}}, {}, {}
    for g, (_, niveaus) in sorted(G.items()):
        nv = [x[:1] for x in niveaus]
        ts = [(p, t[:1]) for p, gg, t in L if gg == g and t]
        if len(nv) < 2 or len(ts) < 3:
            continue
        pads = [p for p, _ in ts]
        s, se, n = bt(pads, np.zeros(len(pads)), obs_g[g])     # doel: enkel jouw antwoorden (neutrale prior)
        info = {'n_vergelijkingen': len(obs_g[g]), 'n_tracks_3plus': int((n >= 3).sum()), 'n_tracks': len(pads), 'actief': False}
        train = [i for i in range(len(pads)) if n[i] >= 3 and pads[i] not in test]
        score = {pads[i]: (float(s[i]), float(se[i]), int(n[i]), 'vergelijkingen') for i in range(len(pads)) if n[i] >= 3}
        if len(train) >= 10:
            Xt, yt = np.stack([vec(pads[i]) for i in train]), s[train]
            k = min(5, len(train))
            P = cross_val_predict(_reg(len(train) - len(train) // k), Xt, yt, cv=KFold(k, shuffle=True, random_state=0))
            info['oof_r2'] = round(float(1 - ((yt - P) ** 2).sum() / max(1e-9, ((yt - yt.mean()) ** 2).sum())), 3)
            regs[g] = _reg(len(train)).fit(Xt, yt)
            oofreg.update({pads[i]: float(q) for i, q in zip(train, P)})
            rest = [i for i in range(len(pads)) if pads[i] not in score]
            if rest:
                for i, q in zip(rest, regs[g].predict(np.stack([vec(pads[i]) for i in rest]))):
                    score[pads[i]] = (float(q), None, int(n[i]), 'regressie')
        if len(score) == len(pads):                              # alle tracks een score: snijpunten
            info['grenzen'] = snijpunten([score[p][0] for p in pads], nv, [t for _, t in ts])
        escore.update(score)
        grenzen[g] = info
    # testset: oude classifier vs score-niveaus (exact / binnen één niveau), ook per genre voor 'actief'
    oud, nieuw_, per = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for p, (g, t) in test.items():
        if g not in G or not t:
            continue
        q_oud = str(tm[g].predict(vec(p)[None])[0])[:1] if g in tm else None
        q_new = niveau(float(regs[g].predict(vec(p)[None])[0]), grenzen[g]['grenzen'], [x[:1] for x in G[g][1]])             if g in regs and 'grenzen' in grenzen[g] else None
        for naam, q, c in (('oud', q_oud, oud), ('score', q_new, nieuw_)):
            if q:
                c['n'] += 1; c['exact'] += q == t; c['binnen1'] += abs(int(q) - int(t)) <= 1; per[g][naam] += q == t
    rapport['testset'] = {'n': len(test), 'oud': dict(oud), 'score': dict(nieuw_)}
    # paarnauwkeurigheid op random vergelijkingen (zonder same/skip): ordent het model ze zoals jij?
    lv = {p: t[:1] for p, _, t in L}
    acc = collections.Counter()
    for r in R:
        if r['source'] != 'random' or r['result'] not in ('A', 'B'):
            continue
        a, b, g = r['pad_a'], r['pad_b'], r['genre']
        want = 1 if r['result'] == 'A' else -1
        ea, eb = verwacht(a, g, lv.get(a)), verwacht(b, g, lv.get(b))
        if ea is not None and eb is not None:
            acc['n_oud'] += 1; acc['oud'] += 1 if np.sign(ea - eb) == want else 0.5 if ea == eb else 0
        if g in regs:
            sa = oofreg.get(a, float(regs[g].predict(vec(a)[None])[0])); sb = oofreg.get(b, float(regs[g].predict(vec(b)[None])[0]))
            acc['n_score'] += 1; acc['score'] += 1 if np.sign(sa - sb) == want else 0
    rapport['paren_random'] = dict(acc)
    for g, info in grenzen.items():
        info['actief'] = bool(info['n_vergelijkingen'] >= MIN_VERG and info['n_tracks_3plus'] >= MIN_TRACKS and 'grenzen' in info
                              and info.get('oof_r2', -1) > 0 and per[g]['score'] >= per[g]['oud'])
        rapport['genres'][g] = {k: info.get(k) for k in ('n_vergelijkingen', 'n_tracks_3plus', 'n_tracks', 'oof_r2', 'actief')}
    # bestanden (afgeleid, elke run opnieuw)
    with open(SCORES, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';'); w.writerow(['pad', 'genre', 'score', 'se', 'n', 'bron'])
        gen = {p: g for p, g, _ in L}
        for p, (sc, e, k, b) in sorted(escore.items()):
            w.writerow([p, gen.get(p, ''), round(sc, 4), '' if e is None else round(e, 4), k, b])
    with open(GRENZEN, 'w', encoding='utf-8') as f:
        json.dump(grenzen, f, ensure_ascii=False, indent=1)
    inb = {}
    for p, v in (inbox or {}).items():
        inb[p] = {g: niveau(float(regs[g].predict(v[None])[0]), grenzen[g]['grenzen'], [x[:1] for x in G[g][1]])
                  for g in regs if grenzen[g]['actief']}
    return {'escore': {p: [round(a, 3), None if e is None else round(e, 3), k, b] for p, (a, e, k, b) in escore.items()},
            'grenzen': grenzen, 'rapport': rapport, 'inbox': inb}

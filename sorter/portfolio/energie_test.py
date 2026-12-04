"""Eerlijke test van energie-kenmerken: trainen op de bibliotheek, scoren ALLEEN op tracks waarvan Vincent
het energieniveau zelf koos (training-ronde, controle-ronde met expliciet niveau, _Luisteren-app).
Plus de 'gewone' kruisvalidatie op alle labels, die vertekend is: die labels komen grotendeels uit een
oude formule op BPM/luidheid (label leakage)."""
import os, sys, csv, re, json, numpy as np, warnings; warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.argv = ['x']
import sorteer as S
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_predict, StratifiedKFold
G = S.genres(); lib = S._load(S.LIB_FP)
z = np.load(os.path.join(S.FP_DIR, 'energie_features.npz'), allow_pickle=True); EF = dict(zip(z['paths'], z['vecs']))
log = S.log_rows()
# --- menselijke energielabels ---
mens = set()
for r in log:
    if r['run'] == 'training-20261204' and not r['reden'].startswith('training-kopie'): mens.add(r['nieuw pad'])
    if r['run'].startswith('luister-2026') and 'niveau' in r['reden'] and re.search(r'niveau [123]', r['reden']): mens.add(r['nieuw pad'])
    m = re.search(r'controle-lijst nr (\d+)', r['reden'])
    if r['run'] == 'controle-besluit-20261204' and m and int(m.group(1)) in {1, 2, 3, 8, 9, 11, 17, 34, 37}: mens.add(r['nieuw pad'])
tj = json.load(open(os.path.join(os.path.dirname(H), 'training.json')))
ans = {a['bestand']: a for a in csv.DictReader(open(os.path.join(os.path.dirname(H), 'training_antwoorden-20261204.csv'), encoding='utf-8-sig'), delimiter=';')}
for k in ('genre', 'energie'):
    for row in tj[k]:
        if row[0] in ans and os.path.exists(os.path.join(S.ROOT, row[1])): mens.add(row[1])   # bleef staan = bevestigd
rows = [(p, *S.label(p, G)) for p in lib]
rows = [(p, g, t) for p, g, t in rows if g in G and t and p in EF and not np.isnan(EF[p]).any()]
print('tracks met energieniveau', len(rows), '| door Vincent zelf gekozen:', sum(p in mens for p, _, _ in rows))
FP = lambda P: np.stack([lib[p] for p in P]); FE = lambda P: np.stack([EF[p] for p in P])
def maak(soort, n):
    if soort == 'vingerafdruk':
        return lambda: make_pipeline(StandardScaler(), PCA(min(32, n - 1), random_state=0), LogisticRegression(C=0.003, max_iter=4000))
    if soort == 'kenmerken':
        return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000))
    d = 3686
    ct = lambda: ColumnTransformer([('fp', make_pipeline(StandardScaler(), PCA(min(32, n - 1), random_state=0)), list(range(d))),
                                    ('ef', StandardScaler(), list(range(d, d + 18)))])
    return lambda: make_pipeline(ct(), LogisticRegression(C=0.01, max_iter=4000))
X = lambda soort, P: FP(P) if soort == 'vingerafdruk' else FE(P) if soort == 'kenmerken' else np.hstack([FP(P), FE(P)])
res = {}
for soort in ['vingerafdruk', 'kenmerken', 'allebei']:
    goed_m = tot_m = goed_cv = tot_cv = 0
    for g in G:
        R = [r for r in rows if r[1] == g]
        if len({t for _, _, t in R}) < 2: continue
        P = [p for p, _, _ in R]; y = np.array([t for _, _, t in R])
        # eerlijk: train op niet-menselijke, test op menselijke
        tr = [i for i, p in enumerate(P) if p not in mens]; te = [i for i, p in enumerate(P) if p in mens]
        if te and len(set(y[tr])) >= 2:
            mdl = maak(soort, len(tr))().fit(X(soort, [P[i] for i in tr]), y[tr])
            pr = mdl.predict(X(soort, [P[i] for i in te])); goed_m += (pr == y[te]).sum(); tot_m += len(te)
        # vertekend: kruisvalidatie op alle labels
        k = min(5, min(np.unique(y, return_counts=True)[1]))
        if k >= 2:
            pr = cross_val_predict(maak(soort, int(len(P) * (k - 1) / k))(), X(soort, P), y, cv=StratifiedKFold(k, shuffle=True, random_state=0))
            goed_cv += (pr == y).sum(); tot_cv += len(y)
    res[soort] = (goed_m / tot_m, tot_m, goed_cv / tot_cv, tot_cv)
    print(f'{soort:13s} eerlijk (jouw labels): {goed_m}/{tot_m} = {goed_m/tot_m*100:.0f}%   |   vertekend (alle labels): {goed_cv/tot_cv*100:.0f}%')
json.dump(res, open(os.path.join(H, 'energie_test.json'), 'w'))

# --- referentie: hoe goed doe je het door altijd het meest voorkomende niveau te kiezen? en hoe ver zit het ernaast? ---
goed_b = tot = naast = 0
mdls = {}
for g in G:
    R = [r for r in rows if r[1] == g]
    if len({t for _, _, t in R}) < 2: continue
    P = [p for p, _, _ in R]; y = np.array([t for _, _, t in R])
    tr = [i for i, p in enumerate(P) if p not in mens]; te = [i for i, p in enumerate(P) if p in mens]
    if not te: continue
    vals, cnt = np.unique(y[tr], return_counts=True); maj = vals[cnt.argmax()]
    goed_b += (y[te] == maj).sum(); tot += len(te)
    mdl = maak('vingerafdruk', len(tr))().fit(X('vingerafdruk', [P[i] for i in tr]), y[tr])
    pr = mdl.predict(X('vingerafdruk', [P[i] for i in te]))
    naast += sum(abs(int(a[0]) - int(b[0])) == 1 for a, b in zip(pr, y[te]))
print(f'altijd meest voorkomende niveau: {goed_b}/{tot} = {goed_b/tot*100:.0f}%')
print(f'vingerafdruk: fout maar 1 niveau ernaast: {naast}/{tot}; 2 niveaus ernaast: {tot - 33 - naast}')

"""Test idee Vincent (4 dec 2026): energie (en trance vs eurodance) beter met een drop-vingerafdruk
en structuur-kenmerken? Eerlijk: alleen Vincents eigen labels, leave-one-out per genre."""
import os, sys, json, numpy as np, warnings; warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.argv = ['x']
import sorteer as S
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
G = S.genres(); lib = S._load(S.LIB_FP); mens = S.mens_labels()
z = np.load(os.path.join(S.FP_DIR, 'drops.npz'), allow_pickle=True)
DF = dict(zip(z['paths'], z['fp'])); DS = dict(zip(z['paths'], z['struct']))
terug = {}
for r in S.log_rows(): terug[r['nieuw pad']] = r['oud pad']
def zoek(d, p):
    n = 0
    while p not in d and p in terug and n < 30: p = terug[p]; n += 1
    return d.get(p)
rows = []
for p in mens:
    g, t = S.label(p, G)
    a, b, c = lib.get(p), zoek(DF, p), zoek(DS, p)
    if g in G and a is not None and b is not None and c is not None and not np.isnan(b).any():
        rows.append((p, g, t, a, b, c))
print('eigen labels bruikbaar:', len(rows), '/', len(mens))
D = 3686
def model(soort, n):
    pca = lambda: make_pipeline(StandardScaler(), PCA(min(16, n - 2), random_state=0))
    if soort == 'gewoon':      ct = [('a', pca(), slice(0, D))]
    elif soort == 'drops':     ct = [('b', pca(), slice(D, 2 * D))]
    elif soort == 'gewoon+drops': ct = [('a', pca(), slice(0, D)), ('b', pca(), slice(D, 2 * D))]
    elif soort == 'gewoon+structuur': ct = [('a', pca(), slice(0, D)), ('c', StandardScaler(), slice(2 * D, 2 * D + 6))]
    else: ct = [('a', pca(), slice(0, D)), ('b', pca(), slice(D, 2 * D)), ('c', StandardScaler(), slice(2 * D, 2 * D + 6))]
    return make_pipeline(ColumnTransformer(ct), LogisticRegression(C=0.05, max_iter=4000))
SOORTEN = ['gewoon', 'drops', 'gewoon+drops', 'gewoon+structuur', 'alles']
res = {'energie': {}, 'trance_vs_euro': {}}
print('\nENERGIE (leave-one-out binnen elk genre, alleen eigen labels)')
per = {s: [0, 0] for s in SOORTEN}; detail = {}
for g in G:
    R = [r for r in rows if r[1] == g and r[2]]
    ys = np.array([r[2] for r in R])
    if len(R) < 12 or len(set(ys)) < 2: continue
    X = np.stack([np.concatenate([r[3], r[4], r[5]]) for r in R])
    vals, cnt = np.unique(ys, return_counts=True)
    detail[g] = {'n': len(R), 'basis': float(cnt.max() / len(R))}
    for s in SOORTEN:
        ok = 0
        for i in range(len(R)):
            m = np.ones(len(R), bool); m[i] = False
            if len(set(ys[m])) < 2: continue
            ok += model(s, m.sum()).fit(X[m], ys[m]).predict(X[i:i + 1])[0] == ys[i]
        detail[g][s] = ok / len(R); per[s][0] += ok; per[s][1] += len(R)
    print(f"{G[g][0]:32s} n={len(R):3d}  basis {detail[g]['basis']:.0%}  " + '  '.join(f'{s} {detail[g][s]:.0%}' for s in SOORTEN))
for s in SOORTEN: print(f'TOTAAL {s:18s} {per[s][0]}/{per[s][1]} = {per[s][0] / per[s][1]:.1%}')
res['energie'] = {'per_genre': detail, 'totaal': {s: per[s][0] / per[s][1] for s in SOORTEN}}
print('\nGENRE: trance (06) vs eurodance (08), eigen labels')
R = [r for r in rows if r[1] in ('06', '08')]; ys = np.array([r[1] for r in R])
X = np.stack([np.concatenate([r[3], r[4], r[5]]) for r in R])
for s in SOORTEN:
    ok = 0
    for i in range(len(R)):
        m = np.ones(len(R), bool); m[i] = False
        ok += model(s, m.sum()).fit(X[m], ys[m]).predict(X[i:i + 1])[0] == ys[i]
    res['trance_vs_euro'][s] = ok / len(R); print(f'{s:18s} {ok}/{len(R)} = {ok / len(R):.0%}')
st = np.stack([r[5] for r in R])
for k, naam in enumerate(['break_aandeel', 'contrast_db', 'aantal_breaks', 'langste_break_s']):
    print(f'  {naam:16s} trance {np.median(st[ys == "06", k]):6.2f}   eurodance {np.median(st[ys == "08", k]):6.2f}')
json.dump(res, open(os.path.join(H, 'drops_test.json'), 'w'), indent=1)

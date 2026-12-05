"""One-time, predetermined test-set check (5 Dec 2026), not a tuning loop: the current energy model (PCA 32) vs PCA 8,
both trained exactly as sorteer._model trains energy (MENS_GEWICHT, MENS_ALLEEN, testset left out), scored ONCE on the
testset tracks. Decision rule fixed beforehand: switch to PCA 8 only if it is better on exact match.
Baseline: always the most common level of the genre's energy training rows (weighted as the model sees them).
  python3 portfolio/testset_energy.py   -> portfolio/testset_energy.json"""
import os, sys, json, collections
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import sorteer as S

G, rows, X, y, energie = S._train_data()                 # testset already excluded here
test = S.testset(); lib = S._load(S.LIB_FP)
terug = {r['nieuw pad']: r['oud pad'] for r in S.log_rows()}
def vec(p):                                              # moved since the last maak: fingerprint still under an older path
    for _ in range(30):
        if p in lib: return lib[p]
        p = terug.get(p, p)
    raise KeyError(p)
assert not set(test) & {p for p, _, _ in rows}
res = {}
for name, k in (('current PCA 32', 32), ('PCA 8', 8)):
    tm = {g: S._mk(k, len(idx)).fit(X[idx], np.array([rows[i][2] for i in idx]), logisticregression__sample_weight=w) for g, (idx, w) in energie.items()}
    c = collections.Counter()
    for p, (g, t) in test.items():
        if g in tm and t:
            q = str(tm[g].predict(vec(p)[None])[0])[:1]
            c['n'] += 1; c['exact'] += q == t; c['binnen1'] += abs(int(q) - int(t)) <= 1
    res[name] = dict(c)
c = collections.Counter()
for p, (g, t) in test.items():
    if g in energie and t:
        idx, w = energie[g]; mc = collections.Counter()
        for i, wi in zip(idx, w):
            mc[rows[i][2][:1]] += wi
        q = mc.most_common(1)[0][0]
        c['n'] += 1; c['exact'] += q == t; c['binnen1'] += abs(int(q) - int(t)) <= 1
res['always most common level'] = dict(c)
res['decision'] = 'switch to PCA 8' if res['PCA 8']['exact'] > res['current PCA 32']['exact'] else 'keep PCA 32'
with open(os.path.join(HERE, 'testset_energy.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=1)
for k, v in res.items():
    print(f'{k:26}', v if isinstance(v, str) else f"exact {v['exact']}/{v['n']} ({v['exact'] / v['n']:.0%}) · within one {v['binnen1']}/{v['n']} ({v['binnen1'] / v['n']:.0%})")

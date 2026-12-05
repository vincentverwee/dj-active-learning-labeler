"""Test for vergelijk.py (Compare mode): Bradley-Terry, ties, undo rows, cut points, testset. Synthetic; writes only a temp file.
  python3 portfolio/vergelijk_test.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import vergelijk as V
import sorteer as S

# 1. fixture shared with btFit in app/index.html: both assert these numbers
s, se, n = V.bt(list('abcd'), [0, 0, .5, 0], [('a', 'b', 1), ('b', 'c', 1), ('a', 'c', .5), ('c', 'd', 0), ('a', 'b', 1)])
assert np.allclose(s, [0.7609, -0.3392, -0.684, 0.7623], atol=1e-3) and np.allclose(se, [1.1329, 1.0737, 1.1171, 1.5728], atol=1e-3) and n.tolist() == [3, 3, 3, 1], s

# 2. recovers a known order: 30 tracks, true scores, 20 simulated answers per track (ties when close)
rng = np.random.default_rng(0); true = rng.normal(0, 3, 30); P = [f't{i}' for i in range(30)]; obs = []
for _ in range(300):
    i, j = rng.choice(30, 2, replace=False); d = true[i] - true[j]
    obs.append((P[i], P[j], .5 if abs(d) < .2 else float(rng.random() < 1 / (1 + np.exp(-d)))))
s, se, n = V.bt(P, np.zeros(30), obs)
rho = np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(true)))[0, 1]
assert rho > 0.9, f'order not recovered: spearman {rho:.2f}'
# more comparisons -> smaller SE; an uncompared track keeps its prior
s2, se2, _ = V.bt(P + ['x'], np.r_[np.zeros(30), 1.0], obs + obs)
assert se2[:30].mean() < se.mean() and abs(s2[30] - 1) < 1e-9 and abs(se2[30] - V.PRIOR_SD) < 1e-9

# 3. ties: two tracks that always tie get the same score
s, _, _ = V.bt(['a', 'b'], [0, 0], [('a', 'b', .5)] * 4)
assert abs(s[0] - s[1]) < 1e-9

# 4. undo rows cancel the last earlier answer of that pair; a retest row is a new row, the original stays
f = os.path.join(tempfile.mkdtemp(), 'v.csv')
open(f, 'w', encoding='utf-8-sig').write('datum;genre;pad_a;pad_b;result;source\n'
    '1;03;a;b;A;uncertain\n2;03;b;a;B;retest\n3;03;c;d;same;random\n4;03;c;d;undo;random\n')
r = V.lees(f)
assert [x['result'] for x in r] == ['A', 'B'] and [x['source'] for x in r] == ['uncertain', 'retest'], r

# 5. cut points keep the folder sizes
sc = np.arange(10.0); cut = V.snijpunten(sc, ['1', '2', '3'], ['1'] * 3 + ['2'] * 5 + ['3'] * 2)
lv = [V.niveau(x, cut, ['1', '2', '3']) for x in sc]
assert (lv.count('1'), lv.count('2'), lv.count('3')) == (3, 5, 2), lv

# 6. testset tracks are never training rows (real data, read-only; skipped before testset.csv exists)
if os.path.exists(S.TESTSET):
    test = S.testset(); rows = S._train_data()[1]
    assert test and not test.keys() & {p for p, _, _ in rows}, 'testset in training data'
print(f'OK: fixture matches, order recovered (spearman {rho:.2f}), ties equal, undo + retest rows, cut points keep sizes'
      + (', testset never trained on' if os.path.exists(S.TESTSET) else ', testset check skipped (no testset.csv yet)'))

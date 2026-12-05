"""Test for sorteer._cv_proba (out-of-fold scores for the Unsure tile). Synthetic data, touches no files.
  python3 portfolio/oof_test.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sorteer as S

rng = np.random.default_rng(0)
# noise with random labels: an in-sample model memorises it, an honest out-of-fold score stays near chance
X = rng.normal(size=(81, 2000)).astype(np.float32)
y = np.array(['a', 'b'] * 40 + ['c'])
# last track: class 'c' with 1 track can't be stratified -> skipped
P = S._cv_proba(X, y, 256)
assert P[-1] is None and all(p is not None for p in P[:-1]), 'tiny class not skipped'
oof_acc = np.mean([max(p, key=p.get) == t for p, t in zip(P[:-1], y[:-1])])
ins = S._mk(256, 80).fit(X[:-1], y[:-1])
ins_acc = np.mean(ins.predict(X[:-1]) == y[:-1])
assert oof_acc < 0.7 and ins_acc > 0.9, f'leak? out-of-fold {oof_acc:.2f} vs in-sample {ins_acc:.2f}'
# weights pass through and every probability row sums to 1
P = S._cv_proba(X[:-1], y[:-1], 32, np.where(np.arange(80) < 20, 5.0, 1.0))
assert all(abs(sum(p.values()) - 1) < 1e-6 for p in P)
print(f'OK: out-of-fold {oof_acc:.2f} vs in-sample {ins_acc:.2f} on noise; tiny class skipped')

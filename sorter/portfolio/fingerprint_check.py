"""Reproducibility check: re-fingerprint a few library tracks with this env and compare them with the stored
vectors in fingerprints/bibliotheek.npz (cosine similarity, ~1.0 = same kind of fingerprint). Read-only.
  python3 portfolio/fingerprint_check.py [n=3]"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import sorteer as S

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
lib = S._load(S.LIB_FP)
paden = random.Random(0).sample([p for p in sorted(lib) if os.path.exists(os.path.join(S.ROOT, p))], n)
S._init()
cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
parts = {'musicnn': slice(0, 2006), 'effnet': slice(2006, 3286), 'discogs400': slice(3286, 3686)}   # see DIM in sorteer.py
worst = 1.0
for p in paden:
    _, v, _, err = S._fingerprint(p)
    if v is None:
        print('problem:', p, err); worst = 0; continue
    c = cos(v, lib[p]); worst = min(worst, c)
    print(f'{c:.5f}  ' + '  '.join(f'{k} {cos(v[s], lib[p][s]):.5f}' for k, s in parts.items()) + '  ' + os.path.basename(p))
print('OK: same fingerprints' if worst > 0.99 else 'DIFFERENT: do not mix these with the stored fingerprints')
sys.exit(0 if worst > 0.99 else 1)

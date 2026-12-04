# Voor/na-figuur van het batch-effect: 82 tracks met afwijkende musicnn-vingerafdruk, herberekend op 4 dec 2026.
import os, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); sys.argv = ['x']
import sorteer as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_score, StratifiedKFold
G = S.genres(); isl = set(open(os.path.join(H, 'batch-effect-tracks.txt')).read().split('\n'))
def data(fp):
    lib = S._load(fp); rows = [(p, *S.label(p, G)) for p in lib]
    rows = [r for r in rows if r[1] and r[1] in G and not r[1].startswith('11')]
    return [r[0] for r in rows], np.stack([lib[r[0]] for r in rows]), np.array([r[1] for r in rows])
fig, axs = plt.subplots(1, 2, figsize=(16, 7.5), dpi=150); fig.patch.set_facecolor('#111')
for ax, (titel, fp) in zip(axs, [('Before: fingerprints from mixed sessions', os.path.join(S.FP_DIR, 'bibliotheek-backup-20261204.npz')),
                                  ('After: the 82 tracks re-fingerprinted', S.LIB_FP)]):
    P, X, y = data(fp)
    Z = TSNE(2, perplexity=35, init='pca', random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(X)))
    m = np.array([p in isl for p in P])
    acc = cross_val_score(make_pipeline(StandardScaler(), PCA(256, random_state=0), LogisticRegression(C=0.003, max_iter=4000)),
                          X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    ax.set_facecolor('#111'); ax.scatter(Z[~m, 0], Z[~m, 1], s=7, c='#555', lw=0, label='other tracks')
    ax.scatter(Z[m, 0], Z[m, 1], s=14, c='#ff4d6d', lw=0, label='the 82 affected tracks')
    ax.set_title(f'{titel}\ngenre accuracy {acc*100:.1f}%', color='w', fontsize=12)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    print(titel, round(acc*100, 1))
lg = axs[1].legend(loc='lower right', frameon=False); [t.set_color('w') for t in lg.get_texts()]
fig.suptitle('Batch effect: 82 tracks from every genre formed a fake cluster because they were fingerprinted with slightly different processing',
             color='w', fontsize=12)
plt.tight_layout(); plt.savefig(os.path.join(H, 'batch-effect.png'), facecolor=fig.get_facecolor())

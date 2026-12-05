# Berekent de t-SNE-coordinaten van de kaart (zelfde instellingen als maak_figuren.py)
# en bewaart ze in kaart_coords.npz, zodat labels toevoegen snel gaat.
import os, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
sys.argv=['x']; import sorteer as S
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
G=S.genres(); lib=S._load(S.LIB_FP)
rows=[(p,*S.label(p,G)) for p in lib]
rows=[r for r in rows if r[1] and r[1] in G and not r[1].startswith('11')]
X=np.stack([lib[p] for p,_,_ in rows]); y=np.array([g for _,g,_ in rows]); P=np.array([p for p,_,_ in rows])
cnt={c:(y==c).sum() for c in set(y)}
keep=np.array([cnt[g]>=5 for g in y]); X,y,P=X[keep],y[keep],P[keep]
Z=TSNE(2,perplexity=35,init='pca',random_state=0).fit_transform(
    PCA(50,random_state=0).fit_transform(StandardScaler().fit_transform(X)))
np.savez(os.path.join(HERE,'kaart_coords.npz'),Z=Z,y=y,P=P)
print('tracks',len(y))

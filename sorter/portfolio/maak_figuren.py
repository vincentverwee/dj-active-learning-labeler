import os, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv=['x']; import sorteer as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score
G=S.genres(); lib=S._load(S.LIB_FP)
top=lambda g: g.split('-')[0] if g.split('-')[0] in G else g   # sub-map (02-Vinyl Classics, 09-Ravermeister) telt bij zijn genre
rows=[(p,*S.label(p,G)) for p in lib if not any(f'/{d}/' in p for d in S.NIET_TRAINEN)]  # DULCI: model traint er ook niet op
rows=[(p,top(g),t) for p,g,t in rows if g and g in G and not g.startswith('11')]  # Sets = op lengte, niet op geluid
X=np.stack([lib[p] for p,_,_ in rows]); y=np.array([g for _,g,_ in rows])
NAMES={'01-Feest':'Feest','01-Meezingers':'Meezingers','01-Remixes':'Remixes','02':'House','03':'Techno','04':'Hardgroove','05':'Acid','06':'Trance','07':'UK Garage','07b':'Bassline','08':'Eurodance','09':'90s Rave','10':'Leftfield','11':'Sets','12':'Reggae & Dub','13':'Downtempo','14':'Drum & Bass'}
order=[c for c in NAMES if c in set(y)]
cnt={c:(y==c).sum() for c in order}
keep=np.isin(y,[c for c in order if cnt[c]>=5]); X,y=X[keep],y[keep]; order=[c for c in order if cnt[c]>=5]
COL={'01-Feest':'#f4a261','01-Meezingers':'#e9c46a','01-Remixes':'#e76f51','02':'#d62828','03':'#adb5bd','04':'#c77dff','05':'#8ac926','06':'#4cc9f0','07':'#ff006e','07b':'#b5179e','08':'#ffbe0b','09':'#3a86ff','10':'#2a9d8f','11':'#999999','12':'#588157','13':'#90be6d','14':'#80ffdb'}
print('tracks',len(y))
# 1. kaart
Z=TSNE(2,perplexity=35,init='pca',random_state=0).fit_transform(PCA(50,random_state=0).fit_transform(StandardScaler().fit_transform(X)))
fig,ax=plt.subplots(figsize=(12,9),dpi=150); fig.patch.set_facecolor('#111'); ax.set_facecolor('#111')
for c in order:
    m=y==c; ax.scatter(Z[m,0],Z[m,1],s=10,c=COL[c],alpha=.8,label=f'{NAMES[c]} ({m.sum()})',lw=0)
ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title(f'My DJ library as the model hears it: {len(y)} tracks, 3,686-number audio fingerprints\nprojected to 2D with t-SNE, coloured by the folder I put each track in (DJ sets left out)',color='w',fontsize=13)
lg=ax.legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False,fontsize=9,markerscale=2)
[t.set_color('w') for t in lg.get_texts()]
plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(__file__),'library-map.png'),facecolor=fig.get_facecolor()); plt.close()
# 2. confusion matrix (5-fold, zelfde classifier als de sorteerder)
mk=make_pipeline(StandardScaler(),PCA(256,random_state=0),LogisticRegression(C=0.003,max_iter=4000))
pred=cross_val_predict(mk,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0))
acc=accuracy_score(y,pred); cm=confusion_matrix(y,pred,labels=order); cmn=cm/cm.sum(1,keepdims=True)
fig,ax=plt.subplots(figsize=(11,9.5),dpi=150)
im=ax.imshow(cmn,cmap='Blues',vmin=0,vmax=1)
lab=[f'{NAMES[c]} ({cnt[c]})' for c in order]
ax.set_xticks(range(len(order))); ax.set_xticklabels([NAMES[c] for c in order],rotation=45,ha='right')
ax.set_yticks(range(len(order))); ax.set_yticklabels(lab)
for i in range(len(order)):
    for j in range(len(order)):
        if cm[i,j]: ax.text(j,i,f'{cmn[i,j]*100:.0f}',ha='center',va='center',fontsize=7,color='w' if cmn[i,j]>.5 else '#333')
ax.set_xlabel('predicted by the model'); ax.set_ylabel('my folder (number of tracks)')
ax.set_title(f'Genre confusion matrix, 5-fold cross-validation (% of each row)\noverall accuracy {acc*100:.1f}%')
plt.colorbar(im,fraction=.04); plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(__file__),'confusion-matrix.png')); plt.close()
print('accuracy',round(acc*100,1))
for i,c in enumerate(order): print(NAMES[c],cnt[c],round(cmn[i,i]*100), 'meest verward met', NAMES[order[int(np.argsort(cmn[i])[-2] if np.argmax(cmn[i])==i else np.argmax(cmn[i]))]])

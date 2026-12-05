# Maakt library-map-labeled.png: dezelfde kaart als library-map.png, met per cluster
# een korte uitleg waarom die tracks samen liggen. Eerst kaart_coords.py draaien.
import os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
HERE=os.path.dirname(os.path.abspath(__file__))
d=np.load(os.path.join(HERE,'kaart_coords.npz')); Z,y=d['Z'],d['y']
NAMES={'01-Feest':'Feest','01-Meezingers':'Meezingers','01-Remixes':'Remixes','02':'House','03':'Techno',
 '04':'Hardgroove','05':'Acid','06':'Trance','07':'UK Garage','07b':'Bassline','08':'Eurodance','09':'90s Rave',
 '10':'Leftfield','12':'Reggae & Dub','13':'Downtempo','14':'Drum & Bass'}
COL={'01-Feest':'#f4a261','01-Meezingers':'#e9c46a','01-Remixes':'#e76f51','02':'#d62828','03':'#adb5bd',
 '04':'#c77dff','05':'#8ac926','06':'#4cc9f0','07':'#ff006e','07b':'#b5179e','08':'#ffbe0b','09':'#3a86ff',
 '10':'#2a9d8f','12':'#588157','13':'#90be6d','14':'#00b4d8'}
def core(g, r=6):
    """Dichtste plek van een genre: het punt met de meeste buren van hetzelfde genre."""
    m=np.where(y==g)[0]; t=cKDTree(Z[m])
    return Z[m[np.argmax([len(t.query_ball_point(Z[i],r)) for i in m])]]
# (genre waar de pijl naar wijst, tekstpositie, uitleg)
LABELS=[
 ('03', (-75, 50), 'TECHNO\ndriving 4/4 kick, little melody'),
 ('05', (-75, 36), 'ACID sits inside Techno:\nsame drums, the model hears\nthe kick more than the 303'),
 ('04', ( 45, 50), 'HARDGROOVE next to Techno:\nfast, percussive, looped'),
 ('06', (-75, 18), 'TRANCE: long builds, big synth leads.\nTight group = modern uplifting\nExtended Mixes (FSOE, Black Hole);\nolder trance spreads through the middle'),
 ('09', (-75, 4),  '90s RAVE next to Trance:\nthe classics are its roots'),
 ('08', ( 45, 30), 'PARTY ZONE: Eurodance + Remixes\nmixed together. These folders\nmean a moment in the night,\nnot one sound'),
 ('07', ( 45, 6),  'UK GARAGE + BASSLINE\none cluster: same 2-step swing,\nbassline = heavier bass'),
 ('02', (-75,-21), 'HOUSE\nthe broad band in the middle,\ntouching almost everything'),
 ('14', (-75,-8),  'DRUM & BASS: fast breakbeats,\nits own small corner'),
 ('01-Feest', ( 45,-16), 'FEEST between House and\nMeezingers: club tracks that\neveryone knows'),
 ('01-Meezingers', ( 45,-34), 'MEEZINGERS\nvocal pop songs: verse,\nchorus, the model hears "song"'),
 ('13', (-75,-36), 'DOWNTEMPO\nslow and atmospheric'),
 ('12', ( 45,-58), 'REGGAE & DUB, own island:\noffbeat skank, slow tempo,\nlive instruments'),
]
LABELS=[l for l in LABELS if l[2]]
fig,ax=plt.subplots(figsize=(16,10),dpi=150); fig.patch.set_facecolor('#111'); ax.set_facecolor('#111')
for g in NAMES:
    m=y==g
    if m.any(): ax.scatter(Z[m,0],Z[m,1],s=9,c=COL[g],alpha=.8,lw=0,label=f'{NAMES[g]} ({m.sum()})')
for g,(tx,ty),txt in LABELS:
    cx,cy=core(g)
    ax.annotate(txt,(cx,cy),(tx,ty),color='w',fontsize=8.5,va='center',ha='left',
        bbox=dict(boxstyle='round,pad=.4',fc='#222',ec=COL[g],lw=1.2),
        arrowprops=dict(arrowstyle='-',color=COL[g],lw=1,shrinkB=2))
ax.set_xlim(-78,72); ax.set_ylim(Z[:,1].min()-5,Z[:,1].max()+8)
ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title(f'My DJ library as the model hears it: {len(y)} tracks, coloured by my folders.\n'
 'Close together = sounds alike to the model. Axes and distances between far-apart clusters mean nothing.',
 color='w',fontsize=12)
lg=ax.legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False,fontsize=9,markerscale=2)
[t.set_color('w') for t in lg.get_texts()]
plt.tight_layout(); plt.savefig(os.path.join(HERE,'library-map-labeled.png'),facecolor=fig.get_facecolor())
print('ok')

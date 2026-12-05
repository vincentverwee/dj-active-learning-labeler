"""Model check: overfitting, learning curve, settings sweep and genre confusions for the sorter models.
Analysis only: changes no model, moves nothing. The 60 testset tracks (testset.csv) are never used, not even to pick
settings; everything is cross-validated on the training data with folds grouped by SONG (versions/remixes of one song
always land in the same fold). Plain (ungrouped) folds are run too: the difference is the "same song leak".
  python3 portfolio/model_check.py        (via WSL: bash wsl-run.sh py portfolio/model_check.py)
-> portfolio/model_check.json, portfolio/figures/*-light.png / *-dark.png (GitHub light and dark theme)"""
import os, sys, re, json, time, collections, warnings; warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # small matrices: 1 BLAS thread is ~40x faster than 12 (oversubscription)
    os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import sorteer as S
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

FIG = os.path.join(HERE, 'figures'); OUT = os.path.join(HERE, 'model_check.json'); CACHE = os.path.join(HERE, 'model_check_cache.npz')
C_NOW, K_NOW, KE_NOW = 0.003, 256, 32                 # the settings in sorteer._mk / _model (not changed here)
CS = np.array([3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]); KS = [32, 64, 128, 256, 512]; KES = [8, 16, 32, 64]   # energy: few tracks per genre
FRACS = [.2, .4, .6, .8, 1.0]; REPEATS = 5
T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:5.0f}s]', *a, flush=True)


# ---------- data (cached: fingerprints + labels exactly as the model trains on them, testset left out) ----------
def data():
    src = [S.LIB_FP, S.MENS, S.TESTSET, S.LOG]
    stamp = np.array([os.path.getmtime(f) if os.path.exists(f) else 0 for f in src])
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        if np.array_equal(z['stamp'], stamp):
            return z['X'], z['y'], list(z['pads']), z['niv'], z['energie'].item()
    G, rows, X, y, energie = S._train_data()
    pads = [p for p, _, _ in rows]; niv = np.array([t for _, _, t in rows])
    energie = {g: (np.array(i), np.array(w)) for g, (i, w) in energie.items()}
    np.savez(CACHE, stamp=stamp, X=X, y=y, pads=np.array(pads), niv=niv, energie=np.array(energie, dtype=object))
    return X, y, pads, niv, energie


# ---------- song key: normalised title without remix/edit/... parts ----------
VERS = r'remix|rmx|edit|re-?edit|bootleg|mix|vip|rework|refix|flip|dub|extended|radio|original|version|remaster(?:ed)?|mashup|cover|live|instrumental|acapella|club|cut|intro|outro'
TAGS = json.load(open(os.path.join(S.FP_DIR, 'tags.json'), encoding='utf-8')) if os.path.exists(os.path.join(S.FP_DIR, 'tags.json')) else {}


def song(p):
    t = (TAGS.get(p) or {}).get('titel', '').strip()
    if not t:                                              # no tag: the part after "Artist - " in the file name
        stem = re.sub(r'^\s*[\dA-Za-z]?\d+[\s.\-_]+', '', os.path.splitext(os.path.basename(p))[0])
        t = stem.split(' - ', 1)[1] if ' - ' in stem else stem
    t = t.lower()
    t = re.sub(r'[\(\[][^\)\]]*\b(?:' + VERS + r'|feat|ft)\b[^\)\]]*[\)\]]', ' ', t)   # (Jaxson Watson Remix), [VIP], (feat. X)
    t = re.sub(r'\s+-\s+.*\b(?:' + VERS + r')\b.*$', '', t)                              # Title - Someone Remix
    t = re.sub(r'\b(?:feat|ft)\b\.?.*$', '', t)
    t = re.sub(r'-[0-9a-f]{8}$', '', t)                                                  # hash suffix
    t = re.sub(r'^the\s+', '', t.strip())
    return re.sub(r'[^a-z0-9]', '', t) or S.norm(p)


# ---------- genre model: scaler + PCA fitted once per fold, smaller PCA = first k components (exact SVD) ----------
def folds(y, groups, seed, grouped=True, k=5):
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed) if grouped else StratifiedKFold(k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def project(X, tr, te, kmax):
    sc = StandardScaler().fit(X[tr]); p = PCA(min(kmax, len(tr) - 1), svd_solver='full', random_state=0).fit(sc.transform(X[tr]))
    return p.transform(sc.transform(X[tr])), p.transform(sc.transform(X[te]))


def lr(C):
    return LogisticRegression(C=C, max_iter=4000)


def genre_runs(X, y, groups):
    """per fold: projections; then every (k, C): train + OOF accuracy; OOF predictions for the current setting"""
    out = {}
    for grouped in (True, False):
        F = folds(y, groups, 0, grouped); P = [project(X, tr, te, max(KS)) for tr, te in F]
        res, pred = {}, np.empty(len(y), dtype=object)
        settings = [(k, C) for k in KS for C in CS] if grouped else [(K_NOW, C_NOW)]
        for k, C in settings:
            c_tr = c_te = n_tr = 0
            for (tr, te), (Ztr, Zte) in zip(F, P):
                m = lr(C).fit(Ztr[:, :k], y[tr])
                c_tr += (m.predict(Ztr[:, :k]) == y[tr]).sum(); n_tr += len(tr)
                q = m.predict(Zte[:, :k]); c_te += (q == y[te]).sum()
                if (k, C) == (K_NOW, C_NOW):
                    pred[te] = q
            res[(k, float(C))] = (c_tr / n_tr, c_te / len(y))
        base = np.mean(np.concatenate([y[te] == collections.Counter(y[tr]).most_common(1)[0][0] for tr, te in F]))
        out[grouped] = {'res': res, 'pred': pred, 'base': float(base)}
        log('genre', 'song-grouped' if grouped else 'plain', 'folds done')
    return out


# ---------- energy: per genre, the model's own rows + weights; scored ONLY on own labels (weight MENS_GEWICHT) ----------
def efolds(ye, ge, seed, grouped=True):
    k = min(5, min(collections.Counter(ye).values()))
    if k < 2:
        return []
    try:
        return [(tr, te) for tr, te in folds(ye, ge, seed, grouped, k) if len(set(ye[tr])) > 1]
    except ValueError:
        return []


def energy_runs(X, niv, energie, groups):
    out = {}
    for grouped in (True, False):
        res = collections.defaultdict(lambda: [0, 0, 0, 0]); base = [0, 0]
        for g, (idx, w) in energie.items():
            ye, ge, own = niv[idx], groups[idx], w == S.MENS_GEWICHT
            for tr, te in efolds(ye, ge, 0, grouped):
                Ztr, Zte = project(X[idx], tr, te, max(KES))
                te_own, tr_own = te[own[te]], tr[own[tr]]
                if not len(te_own):
                    continue
                mc = collections.Counter()                     # weighted, like the model sees it
                for i in tr:
                    mc[ye[i]] += w[i]
                base[0] += (ye[te_own] == mc.most_common(1)[0][0]).sum(); base[1] += len(te_own)
                pos = {i: j for j, i in enumerate(te)}; pos_tr = {i: j for j, i in enumerate(tr)}
                for k, C in ([(k, C) for k in KES for C in CS] if grouped else [(KE_NOW, C_NOW)]):
                    kk = min(k, Ztr.shape[1])
                    m = lr(C).fit(Ztr[:, :kk], ye[tr], sample_weight=w[tr])
                    r = res[(k, float(C))]
                    if len(tr_own):
                        r[0] += (m.predict(Ztr[[pos_tr[i] for i in tr_own], :kk]) == ye[tr_own]).sum(); r[1] += len(tr_own)
                    r[2] += (m.predict(Zte[[pos[i] for i in te_own], :kk]) == ye[te_own]).sum(); r[3] += len(te_own)
        out[grouped] = {'res': {k: (a / max(b, 1), c / max(d, 1), d) for k, (a, b, c, d) in res.items()}, 'base': base[0] / max(base[1], 1), 'n_own': base[1]}
        log('energy', 'song-grouped' if grouped else 'plain', 'folds done')
    return out


# ---------- learning curves (song-grouped, 5 repeats, subsample the training part of each fold) ----------
def learning(X, y, niv, energie, groups):
    gen = {f: [] for f in FRACS}; ene = {f: [] for f in FRACS}
    for r in range(REPEATS):
        rng = np.random.default_rng(r)
        F = folds(y, groups, r)
        for f in FRACS:
            c = 0
            for tr, te in F:
                sub = rng.choice(tr, max(20, int(f * len(tr))), replace=False) if f < 1 else tr
                sc = StandardScaler().fit(X[sub]); p = PCA(min(K_NOW, len(sub) - 1), random_state=0).fit(sc.transform(X[sub]))
                m = lr(C_NOW).fit(p.transform(sc.transform(X[sub])), y[sub])
                c += (m.predict(p.transform(sc.transform(X[te]))) == y[te]).sum()
            gen[f].append(c / len(y))
            ce = ne = 0
            for g, (idx, w) in energie.items():
                ye, own = niv[idx], w == S.MENS_GEWICHT
                for tr, te in efolds(ye, groups[idx], r):
                    sub = rng.choice(tr, max(4, int(f * len(tr))), replace=False) if f < 1 else tr
                    te_own = te[own[te]]
                    if len(set(ye[sub])) < 2 or not len(te_own):
                        continue
                    sc = StandardScaler().fit(X[idx][sub]); p = PCA(min(KE_NOW, len(sub) - 1), random_state=0).fit(sc.transform(X[idx][sub]))
                    m = lr(C_NOW).fit(p.transform(sc.transform(X[idx][sub])), ye[sub], sample_weight=w[sub])
                    ce += (m.predict(p.transform(sc.transform(X[idx][te_own]))) == ye[te_own]).sum(); ne += len(te_own)
            ene[f].append(ce / max(ne, 1))
        log('learning curve repeat', r + 1, 'of', REPEATS)
    return gen, ene


# ---------- charts: one PNG per GitHub theme (light / dark), transparent background ----------
THEMES = {'light': dict(text='#191919', dim='#666666', grid='#e6e6e6', series=['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'], seq=['#ffffff', '#257de0', '#0b3f7a']),
          'dark': dict(text='#efefef', dim='#9c9c9c', grid='#30363d', series=['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b'], seq=['#0d1117', '#338ced', '#cfe4fb'])}


def charts(R, labels):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    os.makedirs(FIG, exist_ok=True)
    for mode, T in THEMES.items():
        plt.rcParams.update({'font.size': 11, 'text.color': T['text'], 'axes.labelcolor': T['dim'], 'axes.edgecolor': T['grid'], 'xtick.color': T['dim'], 'ytick.color': T['dim'],
                             'axes.grid': True, 'grid.color': T['grid'], 'grid.linewidth': .8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                             'axes.titlesize': 12, 'legend.frameon': False, 'savefig.transparent': True, 'savefig.dpi': 150, 'axes.axisbelow': True})
        s = T['series']; save = lambda fig, name: (fig.savefig(os.path.join(FIG, f'{name}-{mode}.png'), bbox_inches='tight'), plt.close(fig))
        # 1. train vs out-of-fold
        fig, ax = plt.subplots(figsize=(7, 3.8)); x = np.arange(2); bw = .26
        bars = [('Training data', [R['genre']['train'], R['energy']['train']]), ('Out-of-fold, song-grouped', [R['genre']['oof'], R['energy']['oof']]),
                ('Out-of-fold, plain folds', [R['genre']['oof_plain'], R['energy']['oof_plain']])]
        for j, (lab, v) in enumerate(bars):
            b = ax.bar(x + (j - 1) * bw, v, bw - .03, color=s[j], label=lab)
            ax.bar_label(b, labels=[f'{q:.0%}' for q in v], padding=2, color=T['text'], fontsize=10)
        ax.axhline(R['genre']['base'], xmin=.05, xmax=.45, color=T['dim'], ls='--', lw=1); ax.axhline(R['energy']['base'], xmin=.55, xmax=.95, color=T['dim'], ls='--', lw=1)
        ax.text(1.42, R['energy']['base'], 'most common\nclass', color=T['dim'], fontsize=9, va='center')
        ax.set_xticks(x, ['Genre (folder labels)', 'Energy (my own labels)']); ax.set_ylim(0, 1.08); ax.set_ylabel('Accuracy'); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
        ax.grid(axis='x', visible=False); ax.set_title('Training vs out-of-fold accuracy (gap = overfitting)', loc='left'); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=3, fontsize=9)
        save(fig, 'model-check-1-overfitting')
        # 2. learning curve
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
        for ax, key, title in zip(axs, ['genre', 'energy'], ['Genre (folder labels)', 'Energy (scored on my own labels)']):
            L = R['learning'][key]; xs = [f * 100 for f in FRACS]; m = [np.mean(L[str(f)]) for f in FRACS]
            ax.fill_between(xs, [min(L[str(f)]) for f in FRACS], [max(L[str(f)]) for f in FRACS], color=s[0], alpha=.22, lw=0)
            ax.plot(xs, m, color=s[0], lw=2, marker='o', ms=6); ax.annotate(f'{m[-1]:.0%}', (xs[-1], m[-1]), xytext=(6, 0), textcoords='offset points', va='center', color=T['text'], fontsize=10)
            ax.axhline(R[key]['base'], color=T['dim'], ls='--', lw=1); ax.text(xs[-1], R[key]['base'] - .02, 'most common class', color=T['dim'], fontsize=9, va='top', ha='right')
            ax.set_title(title, loc='left'); ax.set_xlabel('Share of training tracks used (%)'); ax.set_ylabel('Out-of-fold accuracy'); ax.set_xticks(xs)
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); ax.set_ylim(0, 1)
        fig.suptitle('Learning curve: mean of 5 repeats, band = min-max', x=.01, ha='left', fontweight='bold', color=T['text']); fig.tight_layout()
        save(fig, 'model-check-2-learning-curve')
        # 3. settings sweep
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
        for ax, key, ks, now, title in zip(axs, ['genre', 'energy'], [KS, KES], [(K_NOW, C_NOW), (KE_NOW, C_NOW)], ['Genre', 'Energy (my own labels)']):
            sw = R['sweep'][key]
            for j, k in enumerate(ks):
                v = [sw[f'{k}|{C:.6g}'] for C in CS]
                ax.plot(CS, v, color=s[j], lw=2, marker='o', ms=4, label=f'PCA {k}')
            nv = sw[f'{now[0]}|{now[1]:.6g}']
            ax.plot([now[1]], [nv], 'o', ms=13, mfc='none', mec=T['text'], mew=1.5); ax.annotate('current', (now[1], nv), xytext=(0, -18), textcoords='offset points', ha='center', color=T['text'], fontsize=9)
            ax.set_xscale('log'); ax.set_xlabel('C (regularisation, log scale; smaller = stronger)'); ax.set_ylabel('Out-of-fold accuracy (song-grouped)')
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); ax.set_title(title, loc='left'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.2), ncol=len(ks))
        fig.suptitle('Settings sweep: C x PCA components, current setting circled', x=.01, ha='left', fontweight='bold', color=T['text']); fig.tight_layout()
        save(fig, 'model-check-3-settings-sweep')
        # 4. confusion matrix (row-normalised)
        M = np.array(R['confusion']['matrix'], float); Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(8.6, 7.4))
        ax.imshow(Mn, cmap=LinearSegmentedColormap.from_list('seq', T['seq']), vmin=0, vmax=1); ax.grid(False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if Mn[i, j] >= .1 or i == j:
                    ax.text(j, i, f'{Mn[i, j]:.0%}'.replace('%', ''), ha='center', va='center', fontsize=8, color=('#ffffff' if mode == 'light' else '#0d1117') if Mn[i, j] > .55 else T['text'])
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha='right', fontsize=9); ax.set_yticks(range(len(labels)), labels, fontsize=9)
        ax.set_xlabel('Predicted genre (out-of-fold, song-grouped)'); ax.set_ylabel('Folder genre')
        ax.set_title('Genre confusion, % of each folder (row) predicted as each genre', loc='left'); ax.spines[:].set_visible(False)
        save(fig, 'model-check-4-confusion')
    log('charts saved in', FIG)


def main():
    X, y, pads, niv, energie = data()
    test = S.testset()
    assert not set(pads) & set(test), 'testset tracks in the data'
    groups_key = [song(p) for p in pads]; groups = np.array(groups_key)
    log(f'{len(y)} training tracks, {len(set(groups_key))} songs, testset ({len(test)}) left out')
    # 20 example groups: the biggest, plus the ones named in the brief
    by = collections.defaultdict(list)
    for p, gk in zip(pads, groups_key):
        by[gk].append(os.path.basename(p))
    multi = sorted((k for k in by if len(by[k]) > 1), key=lambda k: -len(by[k]))
    named = [k for k in multi if k in ('ageoflove', 'wayiare')]
    examples = {k: by[k] for k in (named + [k for k in multi if k not in named])[:20]}
    print(f'\n{len(multi)} songs with more than one version; 20 example groups:')
    for k, v in examples.items():
        print(f'  {k}: ' + ' | '.join(v))
    G = genre_runs(X, y, groups)
    E = energy_runs(X, niv, energie, groups)
    gen, ene = learning(X, y, niv, energie, groups)
    labels = sorted(set(y), key=lambda c: (re.sub(r'\D.*', '', c).zfill(3), c))
    ix = {c: i for i, c in enumerate(labels)}; M = np.zeros((len(labels),) * 2, int)
    for t, q in zip(y, G[True]['pred']):
        M[ix[t], ix[q]] += 1
    g_now, g_plain = G[True]['res'][(K_NOW, C_NOW)], G[False]['res'][(K_NOW, C_NOW)]
    e_now, e_plain = E[True]['res'][(KE_NOW, C_NOW)], E[False]['res'][(KE_NOW, C_NOW)]
    best_g = max(G[True]['res'].items(), key=lambda kv: kv[1][1]); best_e = max(E[True]['res'].items(), key=lambda kv: kv[1][1])
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    conf = sorted(((labels[i], labels[j], float(Mn[i, j]), int(M[i, j])) for i in range(len(labels)) for j in range(len(labels)) if i != j), key=lambda x: -x[2])[:5]
    R = {'n_tracks': int(len(y)), 'n_songs': len(set(groups_key)), 'n_multi_version_songs': len(multi), 'testset_left_out': len(test), 'song_examples': examples,
         'settings_now': {'genre': {'C': C_NOW, 'pca': K_NOW}, 'energy': {'C': C_NOW, 'pca': KE_NOW}},
         'genre': {'train': g_now[0], 'oof': g_now[1], 'oof_plain': g_plain[1], 'same_song_leak': g_plain[1] - g_now[1], 'base': G[True]['base'],
                   'best': {'pca': best_g[0][0], 'C': best_g[0][1], 'oof': best_g[1][1]}},
         'energy': {'train': e_now[0], 'oof': e_now[1], 'oof_plain': e_plain[1], 'same_song_leak': e_plain[1] - e_now[1], 'base': E[True]['base'], 'n_own_scored': E[True]['n_own'],
                    'best': {'pca': best_e[0][0], 'C': best_e[0][1], 'oof': best_e[1][1]}},
         'sweep': {'genre': {f'{k}|{C:.6g}': v[1] for (k, C), v in G[True]['res'].items()}, 'energy': {f'{k}|{C:.6g}': v[1] for (k, C), v in E[True]['res'].items()}},
         'learning': {'genre': {str(f): v for f, v in gen.items()}, 'energy': {str(f): v for f, v in ene.items()}},
         'confusion': {'labels': labels, 'matrix': M.tolist(), 'top': conf}}
    R = json.loads(json.dumps(R, default=float))
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    charts(R, labels)
    # summary
    print('\n==== Model check summary (song-grouped 5-fold CV, testset never used) ====')
    for key in ('genre', 'energy'):
        x = R[key]; gap = x['train'] - x['oof']
        print(f"{key:6}: train {x['train']:.0%} vs out-of-fold {x['oof']:.0%} (gap {gap:+.0%}: {'overfitting' if gap > .15 else 'mild' if gap > .07 else 'no real overfitting'}); "
              f"baseline {x['base']:.0%}; plain folds {x['oof_plain']:.0%} -> same-song leak {x['same_song_leak']:+.1%}")
        L = R['learning'][key]; rise = np.mean(L['1.0']) - np.mean(L['0.8'])
        print(f"        learning curve 80% -> 100%: {rise:+.1%} ({'still rising: more labels should help' if rise > .01 else 'flat: more of the same labels helps little'})")
        b = x['best']; now = R['sweep'][key][f"{K_NOW if key == 'genre' else KE_NOW}|{C_NOW:.6g}"]; d = b['oof'] - now
        verdict = 'current is near the best' if d <= .01 else f'best is {d:+.1%} better: your call'
        print(f"        best setting PCA {b['pca']}, C {b['C']:.4g}: {b['oof']:.0%} vs current {now:.0%} ({verdict})")
    print('biggest genre confusions (share of the folder):')
    for a, b, p, n in R['confusion']['top']:
        print(f'  {a} -> {b}: {p:.0%} ({n} tracks)')
    log('done')


if __name__ == '__main__':
    if sys.argv[1:] == ['charts']:                         # redraw from model_check.json, no refit
        R = json.load(open(OUT, encoding='utf-8')); charts(R, R['confusion']['labels'])
    else:
        main()

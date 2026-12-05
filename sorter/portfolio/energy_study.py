"""Energy feature study: do extra features beat the current energy model (fingerprint -> PCA 32 -> LR)?
Analysis only: changes no model, moves nothing. Rules as model_check.py: scored ONLY on my own energy labels,
song-grouped StratifiedGroupKFold per genre, 5 repeats; the 60 testset tracks are not used until the final check.
Every option is compared with the current model on exactly the same rows and folds (paired, per fold).
'Better' = mean paired difference > 0 AND positive in at least 20 of the 25 folds (5 repeats x 5 folds).
Options a) and b) are also trained on own labels only: the old energy folders came from a formula on these same
18 features, so on formula rows a feature model is partly rewarded for copying the formula.
Final check, rule fixed before any result: the a-d option with the highest mean CV exact accuracy is scored ONCE on
the testset next to the current model (testset look #2; #1 was testset_energy.py).
  python3 portfolio/energy_study.py          (via WSL: bash wsl-run.sh py portfolio/energy_study.py)
  python3 portfolio/energy_study.py charts   (redraw from energy_study.json)
  python3 portfolio/energy_study.py final    (the one testset look; refuses a second time)
-> portfolio/energy_study.json, portfolio/figures/energy-study-light.png / -dark.png"""
import os, sys, json, collections, warnings; warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import sorteer as S
import model_check as M
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

OUT = os.path.join(HERE, 'energy_study.json')
REPEATS, K, C_FP, C_FEAT, NEED_POS = 5, 32, 0.003, 0.1, 20       # C fixed beforehand, not tuned
ROWSETS = {'all': ['fp'], 'ef': ['fp', 'ef'], 'drops': ['fp', 'dfp', 'st']}   # rows where these blocks exist
OPTS = [  # name, blocks, row set, train on own labels only, candidate for the final check
    ('current', ['fp'], 'all', False, False),
    ('a) 18 features', ['ef'], 'ef', False, True),
    ('a) 18 features, own labels only', ['ef'], 'ef', True, True),
    ('b) fp + 18 features', ['fp', 'ef'], 'ef', False, True),
    ('b) fp + 18 features, own labels only', ['fp', 'ef'], 'ef', True, True),
    ('ref: current, own labels only', ['fp'], 'ef', True, False),     # separates "own-only training" from "features"
    ('c) fp + drop fp', ['fp', 'dfp'], 'drops', False, True),
    ('d) fp + structure', ['fp', 'st'], 'drops', False, True)]


def remap(f, keys):
    """npz rows are stored under the path at compute time: follow the move log to today's path"""
    z = np.load(os.path.join(S.FP_DIR, f), allow_pickle=True); nieuw = {r['oud pad']: r['nieuw pad'] for r in S.log_rows()}
    out = {}
    for i, p in enumerate(z['paths']):
        q = S.volg(str(p), nieuw)
        if q and not any(np.isnan(np.asarray(z[k][i], float)).any() for k in keys):   # later (recomputed) rows win
            out[q] = [np.asarray(z[k][i], float) for k in keys]
    return out


def table(d, P, j, dim):
    return np.array([d[p][j] if p in d else np.full(dim, np.nan) for p in P])


def pipe(B, blocks, ntr):
    ct, c0 = [], 0
    for b in blocks:
        d = B[b].shape[1]
        ct.append((b, make_pipeline(StandardScaler(), PCA(min(K, ntr - 1), random_state=0)) if b in ('fp', 'dfp') else StandardScaler(), slice(c0, c0 + d))); c0 += d
    return make_pipeline(ColumnTransformer(ct), LogisticRegression(C=C_FP if 'fp' in blocks else C_FEAT, max_iter=4000))


def fit(B, blocks, idx, t, ye, w):
    Z = np.hstack([B[b][idx] for b in blocks])
    return pipe(B, blocks, len(t)).fit(Z[t], ye[t], logisticregression__sample_weight=w[t]), Z


def run(B, rs, niv, energie, groups):
    """{model: {(genre, repeat, fold): (correct, n own scored)}} for one row set"""
    ok = np.all([np.isfinite(B[b]).all(1) for b in ROWSETS[rs]], 0)
    models = [('current', ['fp'], False)] + [(n, b, o) for n, b, r, o, _ in OPTS if r == rs and n != 'current']
    R, rows = collections.defaultdict(dict), [0, 0]
    for g, (idx, w) in energie.items():
        keep = ok[np.array(idx)]; idx, w = np.array(idx)[keep], w[keep]
        ye, own = niv[idx], w == S.MENS_GEWICHT
        rows[0] += len(idx); rows[1] += int(own.sum())
        for r in range(REPEATS):
            for j, (tr, te) in enumerate(M.efolds(ye, groups[idx], r) if len(idx) >= 4 else []):
                te_o = te[own[te]]
                if not len(te_o):
                    continue
                key = (g, r, j); mc = collections.Counter()
                for i in tr:
                    mc[ye[i]] += w[i]
                R['baseline'][key] = (int((ye[te_o] == mc.most_common(1)[0][0]).sum()), len(te_o))
                for name, blocks, own_only in models:
                    t = tr[own[tr]] if own_only else tr
                    if len(set(ye[t])) < 2:
                        continue
                    m, Z = fit(B, blocks, idx, t, ye, w)
                    R[name][key] = (int((m.predict(Z[te_o]) == ye[te_o]).sum()), len(te_o))
    M.log('row set', rs, 'done')
    return R, rows


def acc(D, keys):
    c = sum(D[k][0] for k in keys); n = sum(D[k][1] for k in keys)
    return c / n if n else float('nan')


def summary(R, name):
    keys = list(R[name]); fk = sorted({k[1:] for k in keys})
    per = lambda D: [acc(D, [k for k in keys if k[1] == r]) for r in range(REPEATS)]
    o, c, b = per(R[name]), per(R['current']), per(R['baseline'])
    diffs = [acc(R[name], ks) - acc(R['current'], ks) for f in fk for ks in [[k for k in keys if k[1:] == f]]]
    mean_d, pos = float(np.mean(diffs)), int(sum(d > 0 for d in diffs)); neg = int(sum(d < 0 for d in diffs))
    verdict = 'better' if mean_d > 0 and pos >= NEED_POS else 'worse' if mean_d < 0 and neg >= NEED_POS else 'no difference'
    genres = {g: {'n': sum(R[name][k][1] for k in keys if k[0] == g and k[1] == 0),
                  'exact': acc(R[name], [k for k in keys if k[0] == g]), 'current': acc(R['current'], [k for k in keys if k[0] == g]),
                  'baseline': acc(R['baseline'], [k for k in keys if k[0] == g])} for g in sorted({k[0] for k in keys})}
    return {'exact': float(np.mean(o)), 'min': min(o), 'max': max(o), 'current_same_rows': float(np.mean(c)), 'baseline': float(np.mean(b)),
            'n_own_scored': sum(R[name][k][1] for k in keys if k[1] == 0), 'paired_mean_diff': mean_d, 'folds_positive': pos,
            'folds_negative': neg, 'n_folds': len(diffs), 'verdict': verdict, 'per_genre': genres}


def final_check(best, B, rows_ok, pads, niv, energie):
    """ONE look at the testset: the best option vs the current model, both trained on all their training rows"""
    lib = S._load(S.LIB_FP); terug = {r['nieuw pad']: r['oud pad'] for r in S.log_rows()}
    EF, DR = remap('energie_features.npz', ['vecs']), remap('drops.npz', ['fp', 'struct'])

    def vec(p):                                          # moved since the last maak: fingerprint under an older path
        for _ in range(30):
            if p in lib:
                return lib[p]
            p = terug.get(p, p)
        raise KeyError(p)
    test = S.testset(); TP = list(test)
    TB = {'fp': np.stack([vec(p) for p in TP]), 'ef': table(EF, TP, 0, 18), 'dfp': table(DR, TP, 0, S.DIM), 'st': table(DR, TP, 1, 6)}
    name, blocks, rs, own_only, _ = next(o for o in OPTS if o[0] == best)
    tok = np.all([np.isfinite(TB[b]).all(1) for b in ROWSETS[rs]], 0)
    c = collections.Counter()
    for g, (idx, w) in energie.items():
        sel = [i for i, (p, (tg, t)) in enumerate(test.items()) if tg == g and t and tok[i]]
        if not sel:
            continue
        idx = np.array(idx); ye = niv[idx]; w_all = w
        cur = make_pipeline(StandardScaler(), PCA(min(K, len(idx) - 1), random_state=0), LogisticRegression(C=C_FP, max_iter=4000))
        cur.fit(B['fp'][idx], ye, logisticregression__sample_weight=w_all)            # = the live model (sorteer._model)
        keep = rows_ok[rs][idx]; i2, w2 = idx[keep], w_all[keep]; t = np.flatnonzero(w2 == S.MENS_GEWICHT) if own_only else np.arange(len(i2))
        if len(set(niv[i2][t])) < 2:
            continue
        m, _ = fit(B, blocks, i2, t, niv[i2], w2)
        mc = collections.Counter()
        for i, wi in zip(idx, w_all):
            mc[niv[i][:1]] += wi
        for i in sel:
            truth = test[TP[i]][1]
            q_cur = str(cur.predict(TB['fp'][i:i + 1])[0])[:1]
            q_new = str(m.predict(np.hstack([TB[b][i:i + 1] for b in blocks]))[0])[:1]
            c['n'] += 1; c['current_exact'] += q_cur == truth; c['option_exact'] += q_new == truth; c['baseline_exact'] += mc.most_common(1)[0][0] == truth
    return {'rule': 'the a-d option with the highest mean CV exact accuracy, fixed before any result', 'option': best,
            'n_testset_tracks_scored': c['n'], 'n_testset': len(test), **{k: c[k] for k in ('option_exact', 'current_exact', 'baseline_exact')}}


def load():
    X, y, pads, niv, energie = M.data()
    assert not set(pads) & set(S.testset()), 'testset tracks in the data'
    EF, DR = remap('energie_features.npz', ['vecs']), remap('drops.npz', ['fp', 'struct'])
    B = {'fp': X, 'ef': table(EF, pads, 0, 18), 'dfp': table(DR, pads, 0, S.DIM), 'st': table(DR, pads, 1, 6)}
    rows_ok = {rs: np.all([np.isfinite(B[b]).all(1) for b in bl], 0) for rs, bl in ROWSETS.items()}
    return B, rows_ok, pads, niv, energie


def final():
    """testset look #2, once: refuses when energy_study.json already holds a final check"""
    res = json.load(open(OUT, encoding='utf-8'))
    assert 'final_check' not in res, 'the final check was already done: the testset is looked at once'
    best = max((o for o in OPTS if o[4]), key=lambda o: res['options'][o[0]]['exact'])[0]
    res['final_check'] = json.loads(json.dumps(final_check(best, *load()), default=float))
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    fc = res['final_check']
    print(f"final check (testset look #2): {fc['option']} {fc['option_exact']}/{fc['n_testset_tracks_scored']} vs current {fc['current_exact']} vs baseline {fc['baseline_exact']}")


def main():
    B, rows_ok, pads, niv, energie = load()
    groups = np.array([M.song(p) for p in pads])
    res, runs = {}, {}
    for rs in ROWSETS:
        runs[rs], n = run(B, rs, niv, energie, groups)
        res.setdefault('row_sets', {})[rs] = {'energy_rows': n[0], 'own_rows': n[1]}
        M.log(f'{rs}: {n[0]} energy training rows, {n[1]} own labels')
    res['options'] = {name: {**summary(runs[rs], name), 'row_set': rs} for name, _, rs, _, _ in OPTS}
    res['settings'] = {'pca': K, 'C_fingerprint': C_FP, 'C_features_only': C_FEAT, 'repeats': REPEATS, 'better_rule': f'mean paired diff > 0 and positive in >= {NEED_POS} folds'}
    res = json.loads(json.dumps(res, default=float))
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    charts(res)
    print('\n==== Energy feature study (exact level, own labels only, song-grouped 5x5 CV) ====')
    for rs, v in res['row_sets'].items():
        print(f"row set {rs:5}: {v['energy_rows']} energy training rows, {v['own_rows']} own labels")
    for name, o in res['options'].items():
        print(f"{name:40} {o['exact']:.1%} [{o['min']:.1%}-{o['max']:.1%}]  current same rows {o['current_same_rows']:.1%}  baseline {o['baseline']:.1%}  "
              f"diff {o['paired_mean_diff'] * 100:+.1f} pts, +{o['folds_positive']}/-{o['folds_negative']} of {o['n_folds']} folds -> {o['verdict']}  (n {o['n_own_scored']})")
    M.log('done; testset not used (run "energy_study.py final" once for that)')


def charts(R):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(M.FIG, exist_ok=True)
    names = list(R['options']); O = [R['options'][n] for n in names]; yy = np.arange(len(names))[::-1]
    for mode, T in M.THEMES.items():
        plt.rcParams.update({'font.size': 10, 'text.color': T['text'], 'axes.labelcolor': T['dim'], 'axes.edgecolor': T['grid'], 'xtick.color': T['dim'], 'ytick.color': T['dim'],
                             'axes.grid': True, 'grid.color': T['grid'], 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                             'legend.frameon': False, 'savefig.transparent': True, 'savefig.dpi': 150, 'axes.axisbelow': True})
        s = T['series']; fig, ax = plt.subplots(figsize=(9.5, 4.6))
        for y0, n, o in zip(yy, names, O):
            ax.barh(y0, o['exact'], .62, color=s[0] if n == 'current' else s[1] if n[0] in 'abcd' else T['dim'], alpha=.9)
            ax.plot([o['min'], o['max']], [y0, y0], color=T['text'], lw=1.4)
            ax.plot([o['baseline']] * 2, [y0 - .36, y0 + .36], color=T['dim'], ls='--', lw=1.2)
            if n != 'current':
                ax.plot(o['current_same_rows'], y0, 'D', ms=6, mfc='none', mec=T['text'], mew=1.2)
            note = f"{o['exact']:.0%}" + ('' if n == 'current' else f"   {o['paired_mean_diff'] * 100:+.1f} pts vs current, better in {o['folds_positive']}/{o['n_folds']} folds")
            ax.text(o['max'] + .015, y0, note, va='center', ha='left', fontsize=8.5, color=T['text'])
        ax.set_yticks(yy, [f"{n}  (n {o['n_own_scored']})" for n, o in zip(names, O)]); ax.set_xlim(0, 1.3); ax.set_xticks(np.arange(0, 1.01, .2))
        ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); ax.grid(axis='y', visible=False); ax.set_xlabel('Exact energy level match, out-of-fold, own labels only')
        ax.plot([], [], color=T['text'], lw=1.4, label='min-max over 5 repeats'); ax.plot([], [], color=T['dim'], ls='--', label='most common level (same rows)')
        ax.plot([], [], 'D', mfc='none', mec=T['text'], label='current model, same rows'); ax.legend(loc='upper center', bbox_to_anchor=(.45, -.14), ncol=3, fontsize=8.5)
        ax.set_title('Energy features vs the current model (song-grouped 5-fold CV, 5 repeats)', loc='left')
        fig.savefig(os.path.join(M.FIG, f'energy-study-{mode}.png'), bbox_inches='tight'); plt.close(fig)
    M.log('chart saved in', M.FIG)


if __name__ == '__main__':
    if sys.argv[1:] == ['charts']:
        charts(json.load(open(OUT, encoding='utf-8')))
    elif sys.argv[1:] == ['final']:
        final()
    else:
        main()

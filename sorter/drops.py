"""Drop-vingerafdruk + structuur per track (4 dec 2026, idee van Vincent: trance heeft lange breaks,
het gemiddelde van de track onderschat dan de energie; eurodance blijft constant).
1. Drop-vingerafdruk: dezelfde modellen (musicnn x2 + Discogs-EffNet) als de gewone vingerafdruk, maar op
   de 3 intensiefste stukken van 15 s (luidheid per seconde over de hele track, minstens 30 s uit elkaar),
   i.p.v. op 25/50/75% van de track.
2. Structuur: breakdown-aandeel, contrast drop/break, aantal breaks >= 8 s, langste break, eerste drop.
Werkt in brokken van ~140 s; herhalen tot KLAAR. Opslag: fingerprints/drops.npz."""
import os, sys, time, subprocess, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = sys.argv[:1]
SAVE_ELKE = 100
import numpy as np
import sorteer as S
OUT = os.path.join(S.FP_DIR, 'drops.npz')
STRUCT = ['break_aandeel', 'contrast_db', 'aantal_breaks', 'langste_break_s', 'eerste_drop_rel', 'drop_db']


def luidheid(path):
    raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', path, '-t', '900', '-ac', '1', '-ar', '8000',
                          '-f', 'f32le', '-'], capture_output=True, timeout=120).stdout
    y = np.frombuffer(raw, dtype=np.float32)
    n = len(y) // 8000
    if n < 30: return None
    return 20 * np.log10(np.sqrt((y[:n * 8000].reshape(n, 8000) ** 2).mean(1)) + 1e-9)   # dB per seconde


def structuur(db):
    n = len(db); body = db[int(n * .1):int(n * .9)] if n > 60 else db
    k = np.convolve(db, np.ones(15) / 15, 'valid')                                   # 15 s gemiddelde
    drop = np.percentile(body, 90)
    brk = body < drop - 6
    runs, cur = [], 0
    for b in brk:
        cur = cur + 1 if b else 0
        if cur == 8: runs.append(8)
        elif cur > 8: runs[-1] = cur
    first = int(np.argmax(k >= np.percentile(k, 80))) / max(1, len(k))
    return [brk.mean(), drop - np.percentile(body, 30), len(runs), max(runs) if runs else 0, first, drop]


def drop_starts(db):
    k = np.convolve(db, np.ones(15) / 15, 'valid')
    starts = []
    for i in np.argsort(-k):
        if all(abs(i - s) >= 30 for s in starts): starts.append(int(i))
        if len(starts) == 3: break
    return starts


def werk(rel):
    path = os.path.join(S.ROOT, rel)
    try:
        db = luidheid(path)
        if db is None: return rel, None, None
        st = structuur(db)
        fake = rel  # zelfde berekening als S._fingerprint, maar met eigen startpunten
        import librosa
        nf, mels, E = S._nf(), [], []
        for s0 in drop_starts(db):
            raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-ss', str(s0), '-t', '15', '-i', path,
                                  '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], capture_output=True, timeout=60).stdout
            y = np.frombuffer(raw, dtype=np.float32)
            if len(y) < 16000 * 4: continue
            E.append(S.NETS[2][0](y.copy()))
            m = librosa.feature.melspectrogram(y=y, sr=16000, hop_length=256, n_fft=512, n_mels=96).T
            m = np.log10(10000 * m + 1)
            mels += [m[t:t + nf] for t in range(0, m.shape[0] - nf + 1, nf)]
        if not mels: return rel, None, np.array(st, np.float32)
        b = np.array(mels, dtype=np.float32); parts = []
        for s, x, tr, outs in S.NETS[:2]:
            ny, mp, pen = s.run(outs, {x: b, tr: False}); parts += [ny.mean(0), pen.mean(0), mp.mean(0)]
        E = np.vstack(E); parts += [E.mean(0), S.NETS[2][1](E).mean(0)]
        return rel, np.concatenate(parts).astype(np.float32), np.array(st, np.float32)
    except Exception as e:
        sys.stderr.write(f'FOUT {rel}: {e}\n'); return rel, None, None


def _start():
    S._init()


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    fp, sv = {}, {}
    if os.path.exists(OUT):
        z = np.load(OUT, allow_pickle=True); fp = dict(zip(z['paths'], z['fp'])); sv = dict(zip(z['paths'], z['struct']))
    lib = S._load(S.LIB_FP)
    todo = [p for p in lib if p not in sv and os.path.exists(os.path.join(S.ROOT, p))]
    if os.environ.get('DROPS_ALLEEN_MENS'):        # eerst enkel Vincents eigen labels (voor de test)
        mens = S.mens_labels(); todo = [p for p in todo if p in mens]
    t0 = time.time(); klaar = 0; it = iter(todo); futs = {}
    try:
        with ProcessPoolExecutor(S.WORKERS, initializer=_start) as ex:
            for p in it:
                futs[ex.submit(werk, p)] = p
                if len(futs) >= S.WORKERS * 2: break
            while futs:
                for f in as_completed(list(futs)):
                    p0 = futs.pop(f)
                    try: rel, v, s = f.result()
                    except Exception: rel, v, s = p0, None, None
                    fp[rel] = v if v is not None else np.full(S.DIM, np.nan, np.float32)
                    sv[rel] = s if s is not None else np.full(len(STRUCT), np.nan, np.float32); klaar += 1
                    if klaar % SAVE_ELKE == 0:
                        P = list(sv); np.savez(OUT, paths=np.array(P), fp=np.stack([fp[p] for p in P]),
                                               struct=np.stack([sv[p] for p in P]), namen=np.array(STRUCT))
                        print('tussenstand', len(sv), flush=True)
                    if time.time() - t0 < float(os.environ.get("DROPS_BUDGET", "130")):
                        nxt = next(it, None)
                        if nxt: futs[ex.submit(werk, nxt)] = nxt
                    break
    except Exception as e:
        print('pool gestopt:', e)
    P = list(sv)
    np.savez(OUT, paths=np.array(P), fp=np.stack([fp[p] for p in P]), struct=np.stack([sv[p] for p in P]),
             namen=np.array(STRUCT))
    rest = len([p for p in todo if p not in sv]) if os.environ.get('DROPS_ALLEEN_MENS') else len([p for p in lib if p not in sv])
    print(f'+{klaar}, {len(sv)}/{len(lib)}', 'mislukt:', int(sum(np.isnan(fp[p]).any() for p in P)),
          'KLAAR' if rest == 0 else f'nog {rest}')

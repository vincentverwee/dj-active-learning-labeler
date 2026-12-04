"""Meetbare energie-kenmerken per track (BPM, luidheid, drumdichtheid, helderheid, bas), voor heel de track
en voor de 'drops' (luidste 25% van de 2-secondenvensters). Werkt in brokken van ~140 s: herhalen tot KLAAR.
Opslag: fingerprints/energie_features.npz (paden + kenmerken)."""
import os, sys, time, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = sys.argv[:1] + sys.argv[1:]
import numpy as np
import sorteer as S
OUT = os.path.join(S.FP_DIR, 'energie_features.npz')
NAMEN = ['bpm', 'bpm_gevouwen', 'luid_gem', 'luid_p90', 'luid_bereik', 'onset_ritme', 'onset_kracht',
         'helderheid', 'vlakheid', 'perc_aandeel_drops', 'bas_aandeel', 'hoog_aandeel', 'luid_fractie',
         'drop_luid', 'drop_onset', 'drop_helderheid', 'drop_bas', 'drop_perc']
SR, HOP, NFFT = 11025, 256, 1024

def kenmerken(rel):
    import librosa
    try:
        y, _ = librosa.load(os.path.join(S.ROOT, rel), sr=SR, mono=True, res_type='polyphase', duration=900)
        if len(y) < SR * 10: return rel, None
        St = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
        rms = librosa.feature.rms(S=St, frame_length=NFFT)[0]; db = 20 * np.log10(rms + 1e-9)
        on = librosa.onset.onset_strength(S=librosa.amplitude_to_db(St), sr=SR)
        bpm = float(librosa.feature.tempo(onset_envelope=on, sr=SR, start_bpm=125)[0])
        bf = bpm
        while bf < 90: bf *= 2
        while bf > 180: bf /= 2
        cent = librosa.feature.spectral_centroid(S=St, sr=SR)[0]
        flat = librosa.feature.spectral_flatness(S=St)[0]
        f = librosa.fft_frequencies(sr=SR, n_fft=NFFT); P = St ** 2; tot = P.sum(0) + 1e-12
        bas = P[f < 150].sum(0) / tot; hoog = P[f > 4000].sum(0) / tot
        onsets = librosa.onset.onset_detect(onset_envelope=on, sr=SR, hop_length=HOP)
        dur = len(y) / SR
        w = int(2 * SR / HOP); n = len(rms) // w
        win = rms[:n * w].reshape(n, w).mean(1); top = np.argsort(win)[-max(1, n // 4):]
        m = np.zeros(len(rms), bool)
        for t in top: m[t * w:(t + 1) * w] = True
        L = min(len(m), len(on), len(cent), len(bas)); m = m[:L]
        H, Pm = librosa.decompose.hpss(St[:, :L][:, m], kernel_size=13)
        perc_d = float(((Pm ** 2).sum()) / ((H ** 2).sum() + (Pm ** 2).sum() + 1e-12))
        drop_on = len([o for o in onsets if o < L and m[o]]) / (m.sum() * HOP / SR)
        v = [bpm, bf, db.mean(), np.percentile(db, 90), np.percentile(db, 90) - np.percentile(db, 10),
             len(onsets) / dur, on.mean(), cent.mean(), flat.mean(), perc_d, bas.mean(), hoog.mean(),
             (db > db.max() - 10).mean(),
             db[:L][m].mean(), drop_on, cent[:L][m].mean(), bas[:L][m].mean(), perc_d]
        return rel, np.array(v, np.float32)
    except Exception as e:
        sys.stderr.write(f'FOUT {rel}: {e}\n'); return rel, None

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    st = {}
    if os.path.exists(OUT):
        z = np.load(OUT, allow_pickle=True); st = dict(zip(z['paths'], z['vecs']))
    lib = S._load(S.LIB_FP)
    todo = [p for p in lib if p not in st and os.path.exists(os.path.join(S.ROOT, p))]
    t0 = time.time(); klaar = 0
    try:
      with ProcessPoolExecutor(3) as ex:
          futs = {}
          it = iter(todo)
          for p in it:
              futs[ex.submit(kenmerken, p)] = p
              if len(futs) >= 8: break
          while futs:
              for f in as_completed(list(futs)):
                  p0 = futs.pop(f)
                  try:
                      rel, v = f.result()
                  except Exception:
                      rel, v = p0, None
                  st[rel] = v if v is not None else np.full(len(NAMEN), np.nan, np.float32); klaar += 1
                  if time.time() - t0 < 135:
                      nxt = next(it, None)
                      if nxt: futs[ex.submit(kenmerken, nxt)] = nxt
                  break
    except Exception as e:
        print("pool gestopt:", e)
    np.savez(OUT, paths=np.array(list(st)), vecs=np.stack(list(st.values())), namen=np.array(NAMEN))
    rest = len([p for p in lib if p not in st])
    print('mislukt (NaN):', int(sum(np.isnan(v).any() for v in st.values())))
    print(f'+{klaar}, {len(st)}/{len(lib)}', 'KLAAR' if rest == 0 else f'nog {rest}')

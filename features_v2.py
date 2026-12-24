"""New tongue/swallow measures + generic band powers on the authors' 3-s windows (Kaggle CPU kernel with internet).
Design fixed in PROTOCOL_new_measures.md before running. Per window: the original 23 measures (windows_authors.measures_at), the 8 new
measures, and 295 generic band RMS values (59 sensors x 5 bands). Development people only (split.json).
Usage: python features_v2.py [subject ...] [--runs=1,2]   (env PREP_OUT, PREP_WORKERS)"""
import glob, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import SFREQ, band, fetch, events
from windows_authors import author_windows, measures_at
OUT = os.environ.get('PREP_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else 'data')
WIN, STEP = 3.0, 1.5
LOWER = ['F7', 'F8', 'FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8', 'P7', 'P8']
POLES = ['Fpz', 'Fp1', 'Fp2']
TOP = ['Cz', 'C1', 'C2', 'FCz']
LOWBACK = ['TP7', 'TP8', 'P7', 'P8', 'PO7', 'PO8', 'O1', 'O2']
TEMPLES = ['F7', 'F8', 'FT7', 'FT8', 'T7', 'T8']
GENERIC = {'d': (1, 4), 't': (4, 8), 'a': (8, 13), 'b': (13, 30), 'g': (30, 100)}

def win_rms(power, starts, size):
    """RMS over windows of a (channels, T) or (T,) power signal, via cumulative sums"""
    cs = np.concatenate([np.zeros(power.shape[:-1] + (1,)), np.cumsum(power, axis=-1)], axis=-1)
    return np.sqrt((cs[..., starts + size] - cs[..., starts]) / size)

def new_measures(x, names, starts, size):
    pick = lambda chs: [names.index(c) for c in chs if c in names]
    delta, fast = band(x, .5, 4), band(x, 20, 100)
    grp = lambda s, chs: (s[pick(chs)] ** 2).mean(0)                      # mean power over a sensor group
    low_delta = win_rms(grp(delta, LOWER), starts, size)
    low_fast = win_rms(grp(fast, LOWBACK), starts, size)
    c = {'low_delta': low_delta,
         'low_vs_pole_delta': low_delta / win_rms(grp(delta, POLES), starts, size),
         'low_vs_top_delta': low_delta / win_rms(grp(delta, TOP), starts, size),
         'low_fast': low_fast,
         'low_vs_temple_fast': low_fast / win_rms(grp(fast, TEMPLES), starts, size)}
    # 4: share of delta variance in the first spatial component (chunks keep memory small)
    share = np.empty(len(starts)); off = np.arange(size)
    for i in range(0, len(starts), 64):
        seg = delta[:, starts[i:i + 64, None] + off]                         # (ch, n, size)
        seg = seg - seg.mean(-1, keepdims=True); cov = np.einsum('cnt,dnt->ncd', seg, seg)
        ev = np.linalg.eigvalsh(cov); share[i:i + 64] = ev[:, -1] / ev.sum(-1)
    c['delta_field_share'] = share
    # 7-8: 100 ms muscle envelope on the lower ring
    k = int(.1 * SFREQ); env = np.sqrt(np.convolve(grp(fast, LOWER), np.ones(k) / k, mode='same'))
    E = env[starts[:, None] + off]; mx = E.max(1)
    c['fast_burst'] = mx / np.median(E, 1)
    c['fast_burst_len'] = (E > mx[:, None] / 2).sum(1) / SFREQ
    return pd.DataFrame(c)

def generic(x, names, starts, size):
    cols = {}
    for b, (lo, hi) in GENERIC.items():
        R = win_rms(band(x, lo, hi) ** 2, starts, size)                      # (ch, n)
        for j, ch in enumerate(names): cols[f'g_{b}_{ch}'] = R[j]
    return pd.DataFrame(cols)

def one(arg):
    sub, run = arg
    try:
        import mne; mne.set_log_level('ERROR')
        with tempfile.TemporaryDirectory() as d:
            f = fetch(f'sub-{sub}/eeg/sub-{sub}_task-artifact_run-{run:02d}_eeg.edf', f'{d}/x.edf')
            raw = mne.io.read_raw_edf(f, preload=True)
        raw.pick([c for c in raw.ch_names if raw.get_channel_types([c])[0] == 'eeg'])
        raw.filter(.1, 100.); raw.notch_filter(50.); raw.resample(SFREQ)
        names = raw.ch_names; X = raw.get_data() * 1e6; X = X - X.mean(0, keepdims=True)
        W, _ = author_windows(events(sub, run), WIN, STEP, X.shape[1]); s = W.start.to_numpy(); size = int(WIN * SFREQ)
        M = pd.concat([measures_at(X, names, s, size), new_measures(X, names, s, size), generic(X, names, s, size)], axis=1)
        M.insert(0, 'label', W.label.to_numpy()); M.insert(0, 'start_s', s / SFREQ); M.insert(0, 'run', run); M.insert(0, 'sub', sub)
        return sub, run, M.astype({c: 'float32' for c in M.columns[4:]}), dict(sub=sub, run=run, windows=len(M))
    except Exception as x:
        return sub, run, None, dict(sub=sub, run=run, error=repr(x)[:300])

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    sp = json.load(open((glob.glob('/kaggle/input/**/split.json', recursive=True) + [f'{here}/split.json'])[0]))
    subs = [int(a) for a in sys.argv[1:] if not a.startswith('--')] or sp['dev']
    assert not set(subs) & set(sp['locked']), 'locked people must not be read'
    runs = [int(r) for a in sys.argv[1:] if a.startswith('--runs=') for r in a[7:].split(',')] or [1, 2, 3, 4, 5, 6]
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, r) for s in subs for r in runs]; T, info, t = [], [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 3))) as ex:
        for k, (s, r, W, i) in enumerate(ex.map(one, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s', i, flush=True)
            if W is not None: T.append(W)
    pd.concat(T).to_parquet(f'{OUT}/features_v2.parquet', index=False); json.dump(info, open(f'{OUT}/info_v2.json', 'w'), indent=1)
    bad = [i for i in info if 'error' in i]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)
    assert len(bad) <= .03 * len(info), f'too many failures: {bad[:3]}'

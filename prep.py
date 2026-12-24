"""Prep: hand-made window measures on PhysioMotion Artifact (OpenNeuro ds006386), on a Kaggle CPU kernel.
Each raw EDF is fetched from the public OpenNeuro bucket, reduced, then deleted. Nothing large leaves Kaggle except the
125 Hz copy (float16), kept so later work does not have to download 25 GB again.

Signal steps and measures: 0.1-100 Hz, 50 Hz notch,
250 Hz, average reference, 1 s windows with 0.5 s step, 7 detection measures + band RMS in 5 regions + frontal skew.
Labels come from the dataset's manual annotations (derivatives/Manual_Annotations/subX_runYY.csv).
Usage: python prep.py [subject ...] [--runs=1,2]   (env PREP_OUT, PREP_WORKERS)"""
import io, json, os, sys, tempfile, time, urllib.parse, urllib.request, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew
warnings.filterwarnings('ignore')
S3 = 'https://s3.amazonaws.com/openneuro.org/ds006386'; OUT = os.environ.get('PREP_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else 'data')
SFREQ, WINDOW, STEP = 250, 1.0, 0.5
REGIONS = {'front': ['Fp1', 'Fp2', 'AF7', 'AF8', 'AF3', 'AF4'], 'left': ['F7', 'FT7', 'T7', 'TP7', 'F9', 'P9'],
           'right': ['F8', 'FT8', 'T8', 'TP8', 'F10', 'P10'], 'centre': ['Fz', 'FC1', 'FC2', 'C1', 'C2', 'C3', 'C4'],
           'back': ['O1', 'O2', 'POz', 'PO3', 'PO4', 'PO7', 'PO8', 'Pz']}
TEMPORAL = ['T7', 'T8', 'FT7', 'FT8', 'TP7', 'TP8']
LAYOUTS = {'cap': None,                                         # all 59 sensors
           'six': ['Fp1', 'Fp2', 'Cz', 'Pz', 'T7', 'T8'],       # six-sensor headset layout
           'muse': ['AF7', 'AF8', 'TP7', 'TP8']}                # Muse-2-like (Muse has TP9/TP10; nearest here are TP7/TP8)

def fetch(key, dest=None):
    for a in range(5):
        try:
            with urllib.request.urlopen(f'{S3}/{urllib.parse.quote(key)}', timeout=120) as r:
                if dest is None: return r.read()
                n = int(r.headers['Content-Length'])
                with open(dest, 'wb') as w:
                    while b := r.read(1 << 20): w.write(b)
            if os.path.getsize(dest) == n: return dest
        except Exception:
            if a == 4: raise
        time.sleep(2 ** a)

def band(x, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype='band', fs=SFREQ, output='sos'), x, axis=-1)

def window_measures(x, names):
    """Window measures. For small headsets the left/right eye pair falls back to T7/T8, then AF7/AF8,
    and the frontal channel to AF7/AF8 when Fp1/Fp2 are absent. Regions with no sensor give NaN columns (dropped later)."""
    pick = lambda chs: [names.index(c) for c in chs if c in names]
    eyes, fast, slow = band(x, .5, 15), band(x, 20, 100), band(x, .1, 2)
    frontal = eyes[pick(['Fp1', 'Fp2']) or pick(['AF7', 'AF8'])].mean(0)
    l, r = next(p for p in (('F7', 'F8'), ('T7', 'T8'), ('AF7', 'AF8')) if p[0] in names and p[1] in names)
    eyes_lr = eyes[names.index(r)] - eyes[names.index(l)]
    reg = {k: pick(v) for k, v in REGIONS.items()}
    slow_lr = slow[reg['right']].mean(0) - slow[reg['left']].mean(0); slow_fb = slow[reg['front']].mean(0) - slow[reg['back']].mean(0)
    size, step = int(WINDOW * SFREQ), int(STEP * SFREQ); n = (x.shape[1] - size) // step + 1
    win = lambda s: sliding_window_view(s, size, axis=-1)[..., ::step, :]
    ptp = lambda s: np.ptp(win(s), axis=-1)
    rms = lambda s: np.sqrt(win((s ** 2).mean(0)).mean(-1))
    c = {'start_s': np.arange(n) * step / SFREQ, 'frontal_amplitude': ptp(frontal), 'left_right_eyes': ptp(eyes_lr),
         'temporal_fast': rms(fast[pick(TEMPORAL)]), 'frontal_fast': rms(fast[reg['front']]), 'slow_power': rms(slow),
         'left_right_slow': ptp(slow_lr), 'front_back_slow': ptp(slow_fb), 'frontal_skew': skew(win(frontal), axis=-1)}
    for b, s in [('eyes', eyes), ('fast', fast), ('slow', slow)]:
        for k, i in reg.items(): c[f'{b}_{k}'] = rms(s[i])
    return pd.DataFrame(c)

def events(sub, run):
    """manual annotations are one row per channel; an event is one (start, stop, label)"""
    t = pd.read_csv(io.StringIO(fetch(f'derivatives/Manual_Annotations/sub{sub}_run{run:02d}.csv').decode('utf-8-sig')))
    e = t.groupby(['start_time', 'stop_time', 'label']).channel.agg(list).reset_index()
    e['n_channels'] = e.channel.str.len(); return e.drop(columns='channel').rename(columns={'start_time': 'start', 'stop_time': 'stop'})

def label(W, E, min_overlap=.2):
    """a window gets a label when that label's events cover >= 0.2 s of it, or a whole event lies inside it;
    two qualifying labels -> 'mixed'; no event at all -> 'none'"""
    a = W.start_s.to_numpy(); b = a + WINDOW; out = np.full(len(W), 'none', dtype=object); cover = np.zeros(len(W))
    hits = {}
    for lab, g in E.groupby('label'):
        ov = np.zeros(len(W)); whole = np.zeros(len(W), bool)
        for s, t in zip(g.start, g.stop):
            ov += np.clip(np.minimum(b, t) - np.maximum(a, s), 0, None); whole |= (s >= a) & (t <= b)
        hits[lab] = (ov >= min_overlap) | whole; any_ov = ov > 0
        out[(out == 'none') & any_ov & ~hits[lab]] = 'touch'          # some overlap, below the rule: kept out of training
        cover = np.maximum(cover, ov)
    q = np.array(list(hits.values())); names = np.array(list(hits))
    k = q.sum(0); out[k == 1] = names[q.argmax(0)][k == 1]; out[k > 1] = 'mixed'
    W['label'] = out; W['overlap_s'] = cover; return W

def one(arg):
    sub, run = arg
    try:
        import mne; mne.set_log_level('ERROR')
        with tempfile.TemporaryDirectory() as d:
            f = fetch(f'sub-{sub}/eeg/sub-{sub}_task-artifact_run-{run:02d}_eeg.edf', f'{d}/x.edf')
            raw = mne.io.read_raw_edf(f, preload=True)
        raw.pick([c for c in raw.ch_names if raw.get_channel_types([c])[0] == 'eeg'])
        raw.filter(.1, 100.); raw.notch_filter(50.); raw.resample(SFREQ)
        names = raw.ch_names; X = raw.get_data() * 1e6; E = events(sub, run); res = {}
        for lay, chs in LAYOUTS.items():
            i = list(range(len(names))) if chs is None else [names.index(c) for c in chs]
            x = X[i] - X[i].mean(0, keepdims=True)                                  # average reference over the layout
            W = label(window_measures(x, [names[j] for j in i]), E); W.insert(0, 'layout', lay); W.insert(0, 'run', run); W.insert(0, 'sub', sub); res[lay] = W
        x125 = X[:, ::2] - X[:, ::2].mean(0, keepdims=True)                       # 250 -> 125 Hz (already low-passed at 100 Hz; mild aliasing above 62.5 Hz accepted)
        np.savez_compressed(f'{OUT}/raw125/sub{sub}_run{run:02d}.npz', x=x125.astype('f2'), ch=np.array(names), fs=125)
        E.to_csv(f'{OUT}/events/sub{sub}_run{run:02d}.csv', index=False)
        return sub, run, pd.concat(res.values()), dict(sub=sub, run=run, n_ch=len(names), seconds=X.shape[1] / SFREQ, events=len(E))
    except Exception as x:
        return sub, run, None, dict(sub=sub, run=run, error=repr(x)[:300])

if __name__ == '__main__':
    A = sys.argv[1:]; runs = [int(r) for a in A if a.startswith('--runs=') for r in a[7:].split(',')] or [1, 2, 3, 4, 5, 6]
    subs = [int(a) for a in A if not a.startswith('--')] or list(range(1, 31))
    for d in ('raw125', 'events'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
    jobs = [(s, r) for s in subs for r in runs]; T, info, t = [], [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 3))) as ex:
        for k, (s, r, W, i) in enumerate(ex.map(one, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s', i, flush=True)
            if W is not None: T.append(W)
    pd.concat(T).to_csv(f'{OUT}/windows.csv.gz', index=False); json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1)
    bad = [i for i in info if 'error' in i]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)
    assert len(bad) <= .03 * len(info), f'too many failures: {bad[:3]}'

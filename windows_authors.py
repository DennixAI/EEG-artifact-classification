"""Comparison with the PhysioMotion authors' setup (Kaggle CPU kernel with internet).
Same signal steps and measures as prep.py, but windows cut the way the authors cut them
(github.com/JiangweiYu221/PhysioMotion_Artifact, classification/Preprocess_and_Segment.py):
  - one segment per annotated event (rows grouped by start time), open_base skipped by them
  - first window starts at the event start (kept even if the event is shorter than the window),
    then slide by half a window while the window still ends inside the event
  - the window's label is the event's label
Two window lengths: 3 s (theirs, step 1.5 s) and 1 s (ours, step 0.5 s), to separate window length from the rest.
open_base windows are cut the same way and used only as the calm reference for our inputs.
Only the 20 development people are read (split.json); the 10 locked people are never touched.
Usage: python windows_authors.py   (env PREP_OUT, PREP_WORKERS)"""
import json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import skew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import SFREQ, REGIONS, TEMPORAL, band, fetch, events
OUT = os.environ.get('PREP_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else 'data')
SIZES = {3.0: 1.5, 1.0: 0.5}   # window length -> step

def measures_at(x, names, starts, size):
    """prep.window_measures, evaluated at given start samples instead of a fixed grid"""
    pick = lambda chs: [names.index(c) for c in chs if c in names]
    eyes, fast, slow = band(x, .5, 15), band(x, 20, 100), band(x, .1, 2)
    frontal = eyes[pick(['Fp1', 'Fp2']) or pick(['AF7', 'AF8'])].mean(0)
    l, r = next(p for p in (('F7', 'F8'), ('T7', 'T8'), ('AF7', 'AF8')) if p[0] in names and p[1] in names)
    eyes_lr = eyes[names.index(r)] - eyes[names.index(l)]
    reg = {k: pick(v) for k, v in REGIONS.items()}
    slow_lr = slow[reg['right']].mean(0) - slow[reg['left']].mean(0); slow_fb = slow[reg['front']].mean(0) - slow[reg['back']].mean(0)
    idx = np.asarray(starts)[:, None] + np.arange(size)
    win = lambda s: s[..., idx]
    ptp = lambda s: np.ptp(win(s), axis=-1)
    rms = lambda s: np.sqrt(win((s ** 2).mean(0)).mean(-1))
    c = {'frontal_amplitude': ptp(frontal), 'left_right_eyes': ptp(eyes_lr),
         'temporal_fast': rms(fast[pick(TEMPORAL)]), 'frontal_fast': rms(fast[reg['front']]), 'slow_power': rms(slow),
         'left_right_slow': ptp(slow_lr), 'front_back_slow': ptp(slow_fb), 'frontal_skew': skew(win(frontal), axis=-1)}
    for b, s in [('eyes', eyes), ('fast', fast), ('slow', slow)]:
        for k, i in reg.items(): c[f'{b}_{k}'] = rms(s[i])
    return pd.DataFrame(c)

def author_windows(E, win_s, step_s, n_samples):
    """their rule: rows sorted by start; one segment per start time; label and end from the segment's first row"""
    size, step, rows = int(win_s * SFREQ), int(step_s * SFREQ), []
    E = E.sort_values('start', kind='stable'); ambiguous = int((E.groupby('start').label.nunique() > 1).sum())
    for st, g in E.groupby('start', sort=True):
        first = g.iloc[0]; s0, s1 = int(first.start * SFREQ), int(first.stop * SFREQ); cur = s0
        rows.append((cur, first.label))
        while cur + size <= s1:
            cur += step
            if cur + size > s1: break
            rows.append((cur, first.label))
    W = pd.DataFrame(rows, columns=['start', 'label']); W = W[W.start + size <= n_samples]
    return W.reset_index(drop=True), ambiguous

def one(arg):
    sub, run = arg
    try:
        import mne; mne.set_log_level('ERROR')
        with tempfile.TemporaryDirectory() as d:
            f = fetch(f'sub-{sub}/eeg/sub-{sub}_task-artifact_run-{run:02d}_eeg.edf', f'{d}/x.edf')
            raw = mne.io.read_raw_edf(f, preload=True)
        raw.pick([c for c in raw.ch_names if raw.get_channel_types([c])[0] == 'eeg'])
        raw.filter(.1, 100.); raw.notch_filter(50.); raw.resample(SFREQ)
        names = raw.ch_names; X = raw.get_data() * 1e6; X = X - X.mean(0, keepdims=True)   # full cap, average reference
        E = events(sub, run); res = []; amb = 0
        for win_s, step_s in SIZES.items():
            W, amb = author_windows(E, win_s, step_s, X.shape[1])
            M = measures_at(X, names, W.start.to_numpy(), int(win_s * SFREQ))
            M.insert(0, 'label', W.label.to_numpy()); M.insert(0, 'start_s', W.start.to_numpy() / SFREQ)
            M.insert(0, 'win_s', win_s); M.insert(0, 'run', run); M.insert(0, 'sub', sub); res.append(M)
        return sub, run, pd.concat(res), dict(sub=sub, run=run, events=len(E), ambiguous_starts=amb)
    except Exception as x:
        return sub, run, None, dict(sub=sub, run=run, error=repr(x)[:300])

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    import glob
    sp = json.load(open((glob.glob('/kaggle/input/**/split.json', recursive=True) + [f'{here}/split.json'])[0]))
    subs = [int(a) for a in sys.argv[1:] if not a.startswith('--')] or sp['dev']
    assert not set(subs) & set(sp['locked']), 'locked people must not be read'
    runs = [int(r) for a in sys.argv[1:] if a.startswith('--runs=') for r in a[7:].split(',')] or [1, 2, 3, 4, 5, 6]
    jobs = [(s, r) for s in subs for r in runs]; T, info, t = [], [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 3))) as ex:
        for k, (s, r, W, i) in enumerate(ex.map(one, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s', i, flush=True)
            if W is not None: T.append(W)
    pd.concat(T).to_csv(f'{OUT}/windows_authors.csv.gz', index=False); json.dump(info, open(f'{OUT}/info_authors.json', 'w'), indent=1)
    bad = [i for i in info if 'error' in i]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)
    assert len(bad) <= .03 * len(info), f'too many failures: {bad[:3]}'

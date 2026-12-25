"""Raw 3-s windows at 500 Hz (0.1-240 Hz) for the prototypes (Kaggle CPU kernel with internet).
Same window rule as windows_authors.py (the authors' rule), 14 artifact types, plus up to 24 eyes-open rest windows per
run (evenly spaced) for calibration. Development people only. Signal: 0.1-240 Hz band-pass, notch at 50/100/150/200 Hz,
resample 500 Hz, average reference, microvolts.
Storage: float16 of (microvolts / 16), so values up to ~1 V stay finite (the 125 Hz copy overflowed at 65 mV).
One file per person: win500_sub{N}.npz with x (n, 59, 1500) float16, label, run, start_s, ch, scale=16.
Usage: python windows500.py [subject ...] [--runs=1,2]   (env PREP_OUT, PREP_WORKERS)"""
import glob, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); sys.path[:0] = [HERE, REPO]
from prep import fetch, events
OUT = os.environ.get('PREP_OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else f'{REPO}/data/win500')
FS, WIN_S, STEP_S, SCALE, REST_PER_RUN = 500, 3.0, 1.5, 16.0, 24
T14 = ['blink', 'hor_eyem', 'ver_eyem', 'hor_headm', 'ver_headm', 'chew', 'swallow', 'tongue', 'eyebrow',
       'blink_hor_headm', 'blink_ver_headm', 'blink_eyebrow', 'tongue_eyebrow', 'swallow_eyebrow']

def author_windows(E, n_samples):
    """the authors' rule (as windows_authors.author_windows), at FS"""
    size, step, rows = int(WIN_S * FS), int(STEP_S * FS), []
    for st, g in E.sort_values('start', kind='stable').groupby('start', sort=True):
        first = g.iloc[0]; s0, s1 = int(first.start * FS), int(first.stop * FS); cur = s0
        rows.append((cur, first.label))
        while cur + size <= s1:
            cur += step
            if cur + size > s1: break
            rows.append((cur, first.label))
    W = pd.DataFrame(rows, columns=['start', 'label']); return W[W.start + size <= n_samples].reset_index(drop=True)

def one(arg):
    sub, run, chans = arg
    try:
        import mne; mne.set_log_level('ERROR')
        with tempfile.TemporaryDirectory() as d:
            f = fetch(f'sub-{sub}/eeg/sub-{sub}_task-artifact_run-{run:02d}_eeg.edf', f'{d}/x.edf')
            raw = mne.io.read_raw_edf(f, preload=True)
        raw.pick([c for c in raw.ch_names if raw.get_channel_types([c])[0] == 'eeg'])
        fs_in = raw.info['sfreq']; raw.filter(.1, 240.); raw.notch_filter([50., 100., 150., 200.]); raw.resample(FS)
        names = raw.ch_names; chans = chans or names
        X = raw.get_data(picks=[names.index(c) for c in chans]) * 1e6; X -= X.mean(0, keepdims=True)
        W = author_windows(events(sub, run), X.shape[1])
        art = W[W.label.isin(T14)]; rest = W[W.label == 'open_base']
        if len(rest) > REST_PER_RUN: rest = rest.iloc[np.linspace(0, len(rest) - 1, REST_PER_RUN).round().astype(int)]
        W = pd.concat([art, rest]).sort_values('start'); size = int(WIN_S * FS)
        x = np.stack([X[:, s:s + size] for s in W.start]) / SCALE if len(W) else np.zeros((0, len(chans), size))
        x16 = x.astype(np.float16); assert np.isfinite(x16).all(), 'non-finite after float16'
        info = dict(sub=sub, run=run, fs_in=fs_in, n_ch=len(chans), windows=len(W), rest=len(rest),
                    max_abs_uV=float(np.abs(x).max() * SCALE) if len(W) else 0.)
        return sub, run, dict(x=x16, label=W.label.to_numpy().astype(str), start_s=W.start.to_numpy() / FS, run=np.full(len(W), run), ch=np.array(chans)), info
    except Exception as e:
        return sub, run, None, dict(sub=sub, run=run, error=repr(e)[:300])

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    sp = json.load(open((glob.glob('/kaggle/input/**/split.json', recursive=True) + [f'{REPO}/split.json'])[0]))
    subs = [int(a) for a in sys.argv[1:] if not a.startswith('--')] or sp['dev']
    assert not set(subs) & set(sp['locked']), 'locked people must not be read'
    runs = [int(r) for a in sys.argv[1:] if a.startswith('--runs=') for r in a[7:].split(',')] or [1, 2, 3, 4, 5, 6]
    os.makedirs(OUT, exist_ok=True)
    # canonical channel order from the first run
    _, _, first, i0 = one((subs[0], runs[0], None)); assert first is not None, i0; CH = list(first['ch'])
    jobs = [(s, r, CH) for s in subs for r in runs]; per, info, t = {}, [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 3))) as ex:
        for k, (s, r, d, i) in enumerate(ex.map(one, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s', i, flush=True)
            if d is not None: per.setdefault(s, []).append(d)
            if sum(1 for j in info if j['sub'] == s) == len(runs) and s in per:      # person complete -> write
                P = per.pop(s); np.savez(f'{OUT}/win500_sub{s}.npz', x=np.concatenate([p['x'] for p in P]),
                                         label=np.concatenate([p['label'] for p in P]), start_s=np.concatenate([p['start_s'] for p in P]),
                                         run=np.concatenate([p['run'] for p in P]), ch=np.array(CH), scale=SCALE, fs=FS)
    json.dump(info, open(f'{OUT}/info_win500.json', 'w'), indent=1)
    bad = [i for i in info if 'error' in i]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)
    assert len(bad) <= .03 * len(info), f'too many failures: {bad[:3]}'

"""Locked test, step 1 (FROZEN_vote.md): prepare the 10 locked people locally. Each recording is downloaded once
into a temporary folder, fed to the unchanged features_v2.one and windows500.one, then deleted.
Refuses to run unless TEST_OPENED_vote exists (written by run_test_vote.sh).
Writes data/locked/features_v2_locked.parquet, data/locked/win500_sub{N}.npz, data/locked/info.json."""
import glob, json, os, shutil, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
import prep, features_v2, windows500
OUT = f'{REPO}/data/locked'

def job(arg):
    sub, run, CH = arg
    key = f'sub-{sub}/eeg/sub-{sub}_task-artifact_run-{run:02d}_eeg.edf'
    with tempfile.TemporaryDirectory() as d:
        cached = prep.fetch(key, f'{d}/cached.edf'); orig = prep.fetch
        def fetch(k, dest=None):
            if k == key and dest is not None: shutil.copy(cached, dest); return dest
            return orig(k, dest)
        features_v2.fetch = windows500.fetch = fetch
        _, _, M, i1 = features_v2.one((sub, run)); _, _, w, i2 = windows500.one((sub, run, CH))
    return sub, run, M, w, dict(features=i1, windows=i2)

if __name__ == '__main__':
    assert os.path.exists(f'{HERE}/TEST_OPENED_vote'), 'run via run_test_vote.sh'
    sp = json.load(open(f'{REPO}/split.json')); subs = sp['locked']
    CH = list(np.load(sorted(glob.glob(f'{REPO}/data/win500/win500_sub*.npz'))[0])['ch'])
    os.makedirs(OUT, exist_ok=True); jobs = [(s, r, CH) for s in subs for r in range(1, 7)]
    feats, per, info, t = [], {}, [], time.time()
    with ProcessPoolExecutor(int(os.environ.get('PREP_WORKERS', 4))) as ex:
        for k, (s, r, M, w, i) in enumerate(ex.map(job, jobs)):
            info.append(i); print(f'{k + 1}/{len(jobs)} {time.time() - t:6.0f}s sub {s} run {r}', {n: v.get('error', v.get('windows')) for n, v in i.items()}, flush=True)
            if M is not None: feats.append(M)
            if w is not None: per.setdefault(s, []).append(w)
            if sum(1 for j in jobs[:k + 1] if j[0] == s) == 6 and s in per:
                P = per.pop(s); np.savez(f'{OUT}/win500_sub{s}.npz', x=np.concatenate([p['x'] for p in P]), label=np.concatenate([p['label'] for p in P]),
                                         start_s=np.concatenate([p['start_s'] for p in P]), run=np.concatenate([p['run'] for p in P]),
                                         ch=np.array(CH), scale=windows500.SCALE, fs=windows500.FS)
    pd.concat(feats).to_parquet(f'{OUT}/features_v2_locked.parquet', index=False); json.dump(info, open(f'{OUT}/info.json', 'w'), indent=1, default=str)
    bad = [i for i in info if any('error' in v for v in i.values())]; print(f'done: {len(info) - len(bad)} ok, {len(bad)} failed', flush=True)

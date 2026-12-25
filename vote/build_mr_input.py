"""P6 input (LOG.md): 65 channels x 375 samples at 125 Hz per window, same order as cache/meta.parquet.
59 sensors (anti-alias filtered, decimated 500 -> 125 Hz, divided by the run's rest RMS) + 6 muscle envelopes
(20-100 Hz log RMS over 50 ms in the 5 regions and the lower ring, minus the run's rest level).
python build_mr_input.py [win500 dir] [cache dir]  -> cache/mr_input.npy (float32)"""
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); DATA = f'{REPO}/data'; RES = f'{REPO}/results/vote'; sys.path[:0] = [HERE, REPO]
from prep import REGIONS
from build_encodings import LOWER, bp, FS

def main(src, dst):
    files = sorted(glob.glob(f'{src}/win500_sub*.npz')); meta = pd.read_parquet(f'{dst}/meta.parquet'); out, t = [], time.time()
    aa = butter(8, 50, fs=FS, output='sos')
    for f in files:
        d = np.load(f); ch = list(d['ch']); x = d['x'].astype(np.float32) * float(d['scale']); lab, run = d['label'], d['run']
        groups = [[ch.index(c) for c in chs if c in ch] for chs in list(REGIONS.values()) + [LOWER]]
        slow = sosfiltfilt(aa, x, axis=-1)[..., ::4].astype(np.float32)                            # (n, 59, 375)
        fast = bp(x, 20, 100) ** 2
        env = np.stack([fast[:, g].mean(1) for g in groups], 1)                                      # (n, 6, 1500) power
        env = np.log(np.sqrt(uniform_filter1d(env, 25, axis=-1)) + 1e-3)[..., ::4].astype(np.float32)  # 50 ms RMS, log, 125 Hz
        for r in np.unique(run):
            i = run == r; rest = i & (lab == 'open_base')
            if rest.sum() < 5: rest = lab == 'open_base'
            slow[i] /= np.sqrt((slow[rest] ** 2).mean((0, 2)))[None, :, None] + 1e-6
            env[i] -= np.median(env[rest], (0, 2))[None, :, None]
        out.append(np.concatenate([slow, env], 1)); print(f'{os.path.basename(f)} {time.time() - t:.0f}s', flush=True)
    X = np.concatenate(out); assert len(X) == len(meta) and np.isfinite(X).all(); np.save(f'{dst}/mr_input.npy', X); print(X.shape, 'done')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else f'{DATA}/win500', sys.argv[2] if len(sys.argv) > 2 else f'{DATA}/cache')

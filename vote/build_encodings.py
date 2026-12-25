"""Encodings for P2-P3 (LOG.md) from the 500 Hz windows, locally.
python build_encodings.py [win500 dir] [cache dir]   (defaults data/win500, data/cache)
Writes cache/meta.parquet (sub, run, label, start_s), cache/hf_sensor.npy (n, 59, 3) and cache/hf_region.npy (n, 6, 3)
high-band RMS, cache/cov.npy (n, 6, 59, 59) OAS covariances in 6 bands (float32)."""
import glob, os, sys, time
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from pyriemann.estimation import Covariances
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); DATA = f'{REPO}/data'; RES = f'{REPO}/results/vote'; sys.path[:0] = [HERE, REPO]
from prep import REGIONS
LOWER = ['F7', 'F8', 'FT7', 'FT8', 'T7', 'T8', 'TP7', 'TP8', 'P7', 'P8']
HF = [(105, 145), (155, 195), (205, 240)]
COV_BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 100), (105, 240)]
FS = 500

def bp(x, lo, hi):
    sos = butter(4, [lo, hi], btype='band', fs=FS, output='sos')
    return sosfiltfilt(sos, x, axis=-1, padtype='even', padlen=min(3 * FS // 2, x.shape[-1] - 1)).astype(np.float32)

def main(src, dst):
    os.makedirs(dst, exist_ok=True); files = sorted(glob.glob(f'{src}/win500_sub*.npz'))
    meta, hfs, hfr, covs, t = [], [], [], [], time.time()
    for f in files:
        d = np.load(f); ch = list(d['ch']); x = d['x'].astype(np.float32) * float(d['scale'])
        assert np.isfinite(x).all(), f
        groups = [[ch.index(c) for c in chs if c in ch] for chs in list(REGIONS.values()) + [LOWER]]
        sub = int(os.path.basename(f)[10:-4])
        meta.append(pd.DataFrame(dict(sub=sub, run=d['run'], label=d['label'], start_s=d['start_s'])))
        H = np.stack([np.sqrt((bp(x, lo, hi) ** 2).mean(-1)) for lo, hi in HF], -1)            # (n, 59, 3)
        hfs.append(H); hfr.append(np.stack([np.sqrt((H[:, g] ** 2).mean(1)) for g in groups], 1))   # (n, 6, 3)
        covs.append(np.stack([Covariances('oas').transform(bp(x, lo, hi).astype(np.float64)).astype(np.float32) for lo, hi in COV_BANDS], 1))
        print(f'{os.path.basename(f)}: {len(x)} windows, {time.time() - t:.0f}s', flush=True)
    pd.concat(meta, ignore_index=True).to_parquet(f'{dst}/meta.parquet')
    np.save(f'{dst}/hf_sensor.npy', np.concatenate(hfs)); np.save(f'{dst}/hf_region.npy', np.concatenate(hfr))
    np.save(f'{dst}/cov.npy', np.concatenate(covs)); print('done', flush=True)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else f'{DATA}/win500', sys.argv[2] if len(sys.argv) > 2 else f'{DATA}/cache')

"""Leak checks for P6/P5b (LOG.md).
1. masked: every MiniRocket input sample after the window's own event ends is set to 0 (the rest level after calibration),
   so nothing from the next event or the gap can be used. Then P6 and the three-way vote are rescored.
2. permuted: labels shuffled within the training people (fold 0); the score must fall to chance.
python leakcheck.py   -> leakcheck.json"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_p2p3 as P
from score_p5p6 import MiniRocket, proba_model
from prep import events
from classify import T14
warnings.filterwarnings('ignore')

def event_stop(meta):
    """stop time of the event each window was cut from (authors' rule: window starts inside its event)"""
    stop = np.full(len(meta), np.nan)
    for (s, r), idx in meta.groupby(['sub', 'run']).indices.items():
        E = events(int(s), int(r)); m = meta.iloc[idx]
        for j, (st, lab) in zip(idx, zip(m.start_s.to_numpy(), m.label.to_numpy())):
            e = E[(E.label == lab) & (E.start <= st + 2.5e-3) & (E.stop > st)]
            if len(e): stop[j] = e.stop.max()
    return stop

def main():
    t0 = time.time(); meta = pd.read_parquet(f'{P.CACHE}/meta.parquet'); y, g = meta.label.to_numpy(), meta['sub'].to_numpy()
    oof = np.load(f'{P.DATA}/oof_probs.npz'); used = oof['used']; FP = json.load(open(f'{P.REPO}/folds.json'))['test_people_per_fold']
    stop = event_stop(meta); keep = np.clip(np.round((stop - meta.start_s.to_numpy()) * 125), 1, 375)
    print(f'event stops found for {np.isfinite(stop[used]).mean():.1%} of windows ({time.time() - t0:.0f}s)', flush=True)
    frac = pd.Series(1 - keep[used] / 375, index=y[used]).groupby(level=0).mean().round(2)
    print('share of window after the event ends, by type:', frac.to_dict(), flush=True)
    XM = np.load(f'{P.CACHE}/mr_input.npy'); keep = np.where(np.isfinite(keep), keep, 375).astype(int)
    for i in np.where(keep < 375)[0]: XM[i, :, keep[i]:] = 0
    spec = (P.LR[0], {'logisticregression__C': [.001, .01, .1]}); T = np.array(T14); out = dict(share_after_event=frac.to_dict(), folds=[])
    Pm = np.full((len(y), 14), np.nan, np.float32)
    for f in range(5):
        te = used & np.isin(g, FP[f]); tr = used & ~np.isin(g, FP[f]); t = time.time()
        mr = MiniRocket(XM.shape[1], XM.shape[2], seed=f).fit(XM[tr]); F = np.zeros((len(y), 9240), np.float32); F[tr | te] = mr.transform(XM[tr | te])
        Pm[te], _ = proba_model(F, y, g, tr, te, spec)
        r = {k: P.scores(y[te], T[v[te].argmax(1)]) for k, v in [('P6 masked', Pm), ('P6 original', oof['P6']), ('P5b masked', (oof['B'] + oof['P2b'] + Pm) / 3),
                                                                  ('P5b original', (oof['B'] + oof['P2b'] + oof['P6']) / 3), ('B', oof['B'])]}
        out['folds'].append(dict(fold=f, **r)); print(f'fold {f} ({time.time() - t:.0f}s): ' + ' | '.join(f'{k} {v["bacc"]:.3f}/{v["acc"]:.3f}' for k, v in r.items()), flush=True)
        if f == 0:   # permutation check on the original (unmasked) input
            rng = np.random.default_rng(0); yp = y.copy(); idx = np.where(tr)[0]; yp[idx] = rng.permutation(y[idx])
            XO = np.load(f'{P.CACHE}/mr_input.npy'); mr = MiniRocket(XO.shape[1], XO.shape[2], seed=0).fit(XO[tr])
            Fo = np.zeros((len(y), 9240), np.float32); Fo[tr | te] = mr.transform(XO[tr | te]); del XO
            Pp, _ = proba_model(Fo, yp, g, tr, te, spec); out['permuted_fold0'] = P.scores(y[te], T[Pp.argmax(1)])
            print('permuted labels, fold 0:', out['permuted_fold0'], flush=True)
        json.dump(out, open(f'{P.RES}/leakcheck.json', 'w'), indent=1)
    for k in ('P6 masked', 'P6 original', 'P5b masked', 'P5b original', 'B'):
        print(f'{k:13s} bacc {np.mean([fo[k]["bacc"] for fo in out["folds"]]):.3f} acc {np.mean([fo[k]["acc"] for fo in out["folds"]]):.3f}')

if __name__ == '__main__':
    main()

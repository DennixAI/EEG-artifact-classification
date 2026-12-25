"""P5a, P6, P5b (LOG.md). Runs locally (MiniRocket transform on a GPU if available: CUDA or Apple MPS).
python score_p5p6.py [--folds=0,1] [--steps=probs,mr]   -> p5p6.json, oof_probs.npz, printed table"""
import json, os, sys, time, warnings
from itertools import combinations
import numpy as np, pandas as pd, torch
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_p2p3 as P
from classify import FEATURES, T14
from compare_v2 import calm_log, NEW
warnings.filterwarnings('ignore')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class MiniRocket:
    """MiniRocket (Dempster et al. 2021), multivariate, PPV features; same-length padding throughout"""
    def __init__(self, C, L, n_feat=9996, max_ch=9, seed=0):
        self.rng = np.random.default_rng(seed); idx = list(combinations(range(9), 3))
        W = -np.ones((84, 9), np.float32)
        for k, ii in enumerate(idx): W[k, list(ii)] = 2
        self.W = torch.tensor(W)[:, None].to(DEV)
        self.D = np.unique(np.floor(2 ** np.linspace(0, np.log2((L - 1) / 8), 32)).astype(int))
        self.q = max(1, n_feat // (84 * len(self.D)))
        self.S = []
        for d in self.D:                                       # channel subset per kernel, for this dilation
            S = np.zeros((84, C), np.float32)
            for k in range(84):
                n = int(2 ** self.rng.uniform(0, np.log2(min(C, max_ch) + 1))); S[k, self.rng.choice(C, n, replace=False)] = 1
            self.S.append(torch.tensor(S).to(DEV))

    def _conv(self, X, j):
        Z = torch.einsum('kc,ncl->nkl', self.S[j], X)
        return torch.nn.functional.conv1d(Z, self.W, groups=84, dilation=int(self.D[j]), padding=4 * int(self.D[j]))

    def fit(self, X):
        quant = torch.tensor(((np.arange(self.q) + 1) * ((np.sqrt(5) + 1) / 2)) % 1, dtype=torch.float32, device=DEV)
        self.b = []
        for j in range(len(self.D)):
            ex = torch.tensor(X[self.rng.integers(0, len(X), 84)], device=DEV)           # one random window per kernel
            Z = self._conv(ex, j)                                                      # (84 ex, 84 k, L)
            Zk = Z[torch.arange(84), torch.arange(84)]                                 # kernel k on example k
            self.b.append(torch.quantile(Zk, quant, dim=1).T.contiguous())             # (84, q)
        return self

    def transform(self, X, batch=256):
        out = []
        with torch.no_grad():
            for s in range(0, len(X), batch):
                xb = torch.tensor(X[s:s + batch], device=DEV); F = []
                for j in range(len(self.D)):
                    Z = self._conv(xb, j); F.append((Z[..., None] > self.b[j][None, :, None, :]).float().mean(2).flatten(1))
                out.append(torch.cat(F, 1).cpu().numpy())
        return np.concatenate(out)

def proba_model(X, y, g, tr, te, spec, C=None):
    """fit with C from the inner grid (or a C already chosen by it in p2p3.json), return test probabilities in T14 order"""
    if C is None: m = GridSearchCV(clone(spec[0]), spec[1], cv=GroupKFold(3), scoring='balanced_accuracy', n_jobs=-1).fit(X[tr], y[tr], groups=g[tr]).best_estimator_
    else: m = clone(spec[0]).set_params(logisticregression__C=C).fit(X[tr], y[tr])
    Pr = m.predict_proba(X[te]); return Pr[:, [list(m.classes_).index(l) for l in T14]], m

def main():
    arg = lambda k, d: next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith(f'--{k}=')), d)
    fold_ids = [int(f) for f in arg('folds', '0,1,2,3,4').split(',')]; t0 = time.time()
    meta = pd.read_parquet(f'{P.CACHE}/meta.parquet'); W = pd.read_parquet(f'{P.REPO}/data/features_v2.parquet').reset_index(drop=True)
    iW = P.match(meta, W); ok_m = ~np.isnan(iW); iWi = np.where(ok_m, iW, 0).astype(int)
    B_all = pd.concat([calm_log(W, FEATURES + NEW), W[['frontal_skew']]], axis=1).to_numpy(np.float32)
    B = np.where(ok_m[:, None], B_all[iWi], np.nan); HFr = P.calm_ratio(meta, np.load(f'{P.CACHE}/hf_region.npy'))
    T2b = P.recentred_tangent(meta, np.load(f'{P.CACHE}/cov.npy', mmap_mode='r'))
    XM = np.load(f'{P.CACHE}/mr_input.npy'); y, g = meta.label.to_numpy(), meta['sub'].to_numpy()
    base_ok = np.isin(y, T14) & ok_m & np.isfinite(B).all(1) & np.isfinite(HFr).all(1)
    FP = json.load(open(f'{P.REPO}/folds.json'))['test_people_per_fold']; prev = json.load(open(f'{P.RES}/p2p3.json'))
    print(f'ready {time.time() - t0:.0f}s, {base_ok.sum()} windows, MiniRocket on {DEV}', flush=True)
    PR = {k: np.full((len(y), 14), np.nan, np.float32) for k in ('B', 'P2b', 'P6')}; folds = []
    for f in fold_ids:
        te = base_ok & np.isin(g, FP[f]); tr = base_ok & ~np.isin(g, FP[f]); t = time.time()
        cB = prev['B LR']['folds'][f]['best']['logisticregression__C']; cT = prev['P2b LR']['folds'][f]['best']['logisticregression__C']
        PR['B'][te], _ = proba_model(B, y, g, tr, te, P.LR, cB); PR['P2b'][te], _ = proba_model(T2b, y, g, tr, te, P.LR, cT)
        mr = MiniRocket(XM.shape[1], XM.shape[2], seed=f).fit(XM[tr]); use = tr | te
        F = np.zeros((len(y), 84 * len(mr.D) * mr.q), np.float32); F[use] = mr.transform(XM[use])
        spec = (P.LR[0], {'logisticregression__C': [.001, .01, .1]})
        PR['P6'][te], m6 = proba_model(F, y, g, tr, te, spec)
        T = np.array(T14); R = {}
        for k, Pk in [('B', PR['B']), ('P2b', PR['P2b']), ('P6 MiniRocket', PR['P6']),
                      ('P5a vote B+P2b', (PR['B'] + PR['P2b']) / 2), ('P5b vote B+P2b+P6', (PR['B'] + PR['P2b'] + PR['P6']) / 3)]:
            R[k] = P.scores(y[te], T[Pk[te].argmax(1)])
        R['P6 MiniRocket']['C'] = m6.named_steps['logisticregression'].C
        folds.append(dict(fold=f, results=R))
        print(f'fold {f} ({time.time() - t:.0f}s, {F.shape[1]} MiniRocket features): ' + ' | '.join(f'{k} {v["bacc"]:.3f}/{v["acc"]:.3f}' for k, v in R.items()), flush=True)
        np.savez(f'{P.DATA}/oof_probs.npz', **PR, y=y, g=g, used=base_ok)
        json.dump(dict(folds=folds), open(f'{P.RES}/p5p6.json', 'w'), indent=1)
    used = base_ok & np.isin(g, [p for f in fold_ids for p in FP[f]]); T = np.array(T14); summ = {}
    from sklearn.metrics import recall_score
    allP = {'B': PR['B'], 'P2b': PR['P2b'], 'P6 MiniRocket': PR['P6'], 'P5a vote B+P2b': (PR['B'] + PR['P2b']) / 2,
            'P5b vote B+P2b+P6': (PR['B'] + PR['P2b'] + PR['P6']) / 3}
    print(f'\n{"model":20s} {"acc":>12s}  bacc    F1   | tongue swallow t+eb s+eb eyebrow blink ver_eyem   vs B: bacc, folds better')
    for k, Pk in allP.items():
        fb = np.array([fo['results'][k]['bacc'] for fo in folds]); fa = [fo['results'][k]['acc'] for fo in folds]
        rec = dict(zip(T14, recall_score(y[used], T[Pk[used].argmax(1)], labels=T14, average=None).round(3).tolist()))
        d = fb - np.array([fo['results']['B']['bacc'] for fo in folds])
        summ[k] = dict(acc=float(np.mean(fa)), acc_sd=float(np.std(fa)), bacc=float(fb.mean()), f1=float(np.mean([fo['results'][k]['f1'] for fo in folds])),
                       recall=rec, bacc_vs_B=d.round(4).tolist())
        r = rec
        print(f'{k:20s} {np.mean(fa):.3f}±{np.std(fa):.3f} {fb.mean():.3f} {summ[k]["f1"]:.3f} | {r["tongue"]:.2f}   {r["swallow"]:.2f}    {r["tongue_eyebrow"]:.2f} '
              f'{r["swallow_eyebrow"]:.2f}  {r["eyebrow"]:.2f}   {r["blink"]:.2f}  {r["ver_eyem"]:.2f}      {d.mean():+.3f}, {(d > 0).sum()}/{len(d)}')
    json.dump(dict(folds=folds, summary=summ), open(f'{P.RES}/p5p6.json', 'w'), indent=1)

if __name__ == '__main__':
    main()

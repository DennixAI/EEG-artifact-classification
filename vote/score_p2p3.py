"""Score P2-P3 and fusion F (LOG.md) on the same windows and folds. Runs locally.
python score_p2p3.py [--sets=B,P3a,...] [--folds=0,1]   -> p2p3.json + printed table"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.tangentspace import tangent_space
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); DATA = f'{REPO}/data'; RES = f'{REPO}/results/vote'; sys.path[:0] = [HERE, REPO]
from classify import FEATURES, T14
from compare_v2 import calm_log, NEW
warnings.filterwarnings('ignore')
CACHE = os.environ.get('CACHE', f'{DATA}/cache')
LR = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced')), {'logisticregression__C': [.001, .01, .1, 1.]})
SV = (make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced')), {'svc__C': [.1, 1., 10.]})

def match(meta, W):
    """row in features_v2 for each 500 Hz window: same sub, run, label, start within 5 ms"""
    a = meta.reset_index().rename(columns={'index': 'i500'}).sort_values('start_s')
    b = W[['sub', 'run', 'label', 'start_s']].reset_index().rename(columns={'index': 'iW'}).sort_values('start_s')
    a['run'] = a.run.astype(int); b['run'] = b.run.astype(int); a['sub'] = a['sub'].astype(int); b['sub'] = b['sub'].astype(int)
    m = pd.merge_asof(a, b, on='start_s', by=['sub', 'run', 'label'], tolerance=.005, direction='nearest')
    return m.sort_values('i500').iW.to_numpy()

def calm_ratio(meta, F, min_rest=10):
    """log(F / median over the run's eyes-open rest windows); the person's rest if the run has < min_rest"""
    out = np.full(F.shape, np.nan, np.float32); lab = meta.label.to_numpy()
    for (s, r), idx in meta.groupby(['sub', 'run']).indices.items():
        rest = idx[lab[idx] == 'open_base']
        if len(rest) < min_rest: rest = np.where((meta['sub'].to_numpy() == s) & (lab == 'open_base'))[0]
        out[idx] = np.log(F[idx] / np.median(F[rest], 0))
    return out.reshape(len(F), -1)

def recentred_tangent(meta, C, min_rest=5):
    """P2b: each run's covariances whitened by the Riemannian mean of its rest windows, tangent space at identity"""
    n, nb, c, _ = C.shape; out = np.zeros((n, nb, c * (c + 1) // 2), np.float32); lab = meta.label.to_numpy(); I = np.eye(c)
    for (s, r), idx in meta.groupby(['sub', 'run']).indices.items():
        rest = idx[lab[idx] == 'open_base']
        if len(rest) < min_rest: rest = np.where((meta['sub'].to_numpy() == s) & (lab == 'open_base'))[0]
        for b in range(nb):
            Wh = invsqrtm(mean_riemann(C[rest, b].astype(np.float64)))
            out[idx, b] = tangent_space(Wh @ C[idx, b].astype(np.float64) @ Wh, I)
    return out.reshape(n, -1)

def scores(y, p): return dict(acc=float(accuracy_score(y, p)), bacc=float(balanced_accuracy_score(y, p)), f1=float(f1_score(y, p, average='macro')))

def main():
    arg = lambda k, d: next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith(f'--{k}=')), d)
    os.makedirs(RES, exist_ok=True); want = arg('sets', 'B,P3a,P3b,P2a,P2b,F').split(','); fold_ids = [int(f) for f in arg('folds', '0,1,2,3,4').split(',')]
    t0 = time.time(); meta = pd.read_parquet(f'{CACHE}/meta.parquet')
    W = pd.read_parquet(f'{REPO}/data/features_v2.parquet').reset_index(drop=True); iW = match(meta, W)
    print(f'{len(meta)} windows at 500 Hz, {np.isnan(iW).sum()} unmatched', flush=True)
    B_all = pd.concat([calm_log(W, FEATURES + NEW), W[['frontal_skew']]], axis=1).to_numpy(np.float32)
    G_all = calm_log(W, [c for c in W.columns if c.startswith('g_')]).to_numpy(np.float32)
    ok_m = ~np.isnan(iW); iWi = np.where(ok_m, iW, 0).astype(int)
    B = np.where(ok_m[:, None], B_all[iWi], np.nan); G = np.where(ok_m[:, None], G_all[iWi], np.nan)
    HFr = calm_ratio(meta, np.load(f'{CACHE}/hf_region.npy')); HFs = calm_ratio(meta, np.load(f'{CACHE}/hf_sensor.npy'))
    C = np.load(f'{CACHE}/cov.npy', mmap_mode='r') if {'P2a', 'P2b', 'F'} & set(want) else None
    T2b = recentred_tangent(meta, np.asarray(C)) if {'P2b', 'F'} & set(want) else None
    print(f'encodings ready {time.time() - t0:.0f}s', flush=True)
    sets = {'B': lambda: B, 'P3a': lambda: np.hstack([B, HFr]), 'P3b': lambda: np.hstack([G, HFs]),
            'P2a': lambda: None, 'P2b': lambda: T2b, 'F': lambda: np.hstack([B, HFr, T2b])}
    y_all, g_all = meta.label.to_numpy(), meta['sub'].to_numpy()
    FP = json.load(open(f'{REPO}/folds.json'))['test_people_per_fold']
    base_ok = np.isin(y_all, T14) & ok_m & np.isfinite(B).all(1) & np.isfinite(HFr).all(1)
    print(f'{base_ok.sum()} artifact windows used, {len(np.unique(g_all[base_ok]))} people', flush=True)
    res = json.load(open(f'{RES}/p2p3.json')) if os.path.exists(f'{RES}/p2p3.json') else {}
    for name in want:
        for mname, spec in [('LR', LR), ('SVM', SV)]:
            if mname == 'SVM' and name not in ('B', 'P3a'): continue
            key = f'{name} {mname}'; R = dict(folds=[]); pred = np.empty(len(y_all), object); t = time.time()
            for f in fold_ids:
                te = base_ok & np.isin(g_all, FP[f]); tr = base_ok & ~np.isin(g_all, FP[f])
                if name == 'P2a':   # tangent space at the training people's Riemannian mean, per band
                    X = np.zeros((len(y_all), C.shape[1], C.shape[2] * (C.shape[2] + 1) // 2), np.float32); use = tr | te
                    for b in range(C.shape[1]):
                        Cb = np.asarray(C[:, b]).astype(np.float64); ref = mean_riemann(Cb[tr])
                        X[use, b] = tangent_space(Cb[use], ref)
                    X = X.reshape(len(y_all), -1)
                else: X = sets[name]()
                m = GridSearchCV(clone(spec[0]), spec[1], cv=GroupKFold(3), scoring='balanced_accuracy', n_jobs=-1).fit(X[tr], y_all[tr], groups=g_all[tr])
                p = m.predict(X[te]).astype(str); pred[te] = p
                R['folds'].append(dict(fold=f, best=m.best_params_, **scores(y_all[te], p)))
                print(f'  {key} fold {f}: bacc {R["folds"][-1]["bacc"]:.3f} acc {R["folds"][-1]["acc"]:.3f} {m.best_params_} ({time.time() - t:.0f}s)', flush=True)
            used = base_ok & np.isin(g_all, [p for f in fold_ids for p in FP[f]])
            R |= {k: float(np.mean([fo[k] for fo in R['folds']])) for k in ('acc', 'bacc', 'f1')}
            R['acc_sd'] = float(np.std([fo['acc'] for fo in R['folds']]))
            R['recall'] = dict(zip(T14, recall_score(y_all[used], pred[used].astype(str), labels=T14, average=None).round(3).tolist()))
            res[key] = R; json.dump(res, open(f'{RES}/p2p3.json', 'w'), indent=1)
            print(f'{key:8s} acc {R["acc"]:.3f}±{R["acc_sd"]:.3f} bacc {R["bacc"]:.3f} F1 {R["f1"]:.3f} | tongue {R["recall"]["tongue"]:.2f} '
                  f'swallow {R["recall"]["swallow"]:.2f} t+eb {R["recall"]["tongue_eyebrow"]:.2f} s+eb {R["recall"]["swallow_eyebrow"]:.2f} '
                  f'eyebrow {R["recall"]["eyebrow"]:.2f} ver_eyem {R["recall"]["ver_eyem"]:.2f}', flush=True)
            ref = res.get(f'B {mname}')
            if ref and name != 'B' and len(ref['folds']) == len(R['folds']):
                d = np.array([a['bacc'] - b['bacc'] for a, b in zip(R['folds'], ref['folds'])])
                print(f'   vs B {mname}: bacc {d.mean():+.3f}, better in {(d > 0).sum()}/{len(d)} folds {np.round(d, 3).tolist()}', flush=True)

if __name__ == '__main__':
    main()

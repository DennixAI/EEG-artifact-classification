"""Locked test, step 2 (FROZEN_vote.md): train the frozen vote on all 20 development people, score the locked people once.
python final_test.py            -> final_test.json (needs TEST_OPENED_vote and data/locked/)
python final_test.py --dry-run  -> trains on dev minus fold-0 people, tests on fold-0 people (must reproduce fold 0 of P5b)"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_p2p3 as P
from score_p5p6 import MiniRocket
from classify import FEATURES, T14
from compare_v2 import calm_log, NEW
warnings.filterwarnings('ignore')
GRID_WIDE = {'logisticregression__C': [.001, .01, .1]}

def encode(cache, feats):
    """B, high-band filter, P2b tangent, MiniRocket input, labels, people for one set of people"""
    meta = pd.read_parquet(f'{cache}/meta.parquet'); W = pd.read_parquet(feats).reset_index(drop=True)
    iW = P.match(meta, W); ok_m = ~np.isnan(iW); iWi = np.where(ok_m, iW, 0).astype(int)
    B_all = pd.concat([calm_log(W, FEATURES + NEW), W[['frontal_skew']]], axis=1).to_numpy(np.float32)
    B = np.where(ok_m[:, None], B_all[iWi], np.nan); HFr = P.calm_ratio(meta, np.load(f'{cache}/hf_region.npy'))
    T2b = P.recentred_tangent(meta, np.load(f'{cache}/cov.npy', mmap_mode='r')); XM = np.load(f'{cache}/mr_input.npy')
    y, g = meta.label.to_numpy(), meta['sub'].to_numpy()
    ok = np.isin(y, T14) & ok_m & np.isfinite(B).all(1) & np.isfinite(HFr).all(1)
    return dict(B=B[ok], T2b=T2b[ok], XM=XM[ok], y=y[ok], g=g[ok], unmatched=int((~ok_m & np.isin(y, T14)).sum()))

def fit_proba(spec, Xtr, ytr, gtr, Xte):
    m = GridSearchCV(clone(spec[0]), spec[1], cv=GroupKFold(3), scoring='balanced_accuracy', n_jobs=-1).fit(Xtr, ytr, groups=gtr)
    Pr = m.predict_proba(Xte); return Pr[:, [list(m.classes_).index(l) for l in T14]], m.best_params_

def report(y, g, Pk):
    T = np.array(T14); p = T[Pk.argmax(1)]; s = P.scores(y, p)
    per = {int(k): float(P.balanced_accuracy_score(y[g == k], p[g == k])) for k in np.unique(g)}
    rng = np.random.default_rng(0); people = np.unique(g); bs = []
    for _ in range(2000):
        pick = rng.choice(people, len(people)); idx = np.concatenate([np.where(g == k)[0] for k in pick])
        bs.append((P.accuracy_score(y[idx], p[idx]), P.balanced_accuracy_score(y[idx], p[idx])))
    bs = np.array(bs)
    return s | dict(acc_ci=np.percentile(bs[:, 0], [2.5, 97.5]).round(3).tolist(), bacc_ci=np.percentile(bs[:, 1], [2.5, 97.5]).round(3).tolist(),
                    per_person_bacc=per, recall=dict(zip(T14, recall_score(y, p, labels=T14, average=None).round(3).tolist())))

def main():
    dry = '--dry-run' in sys.argv; t0 = time.time()
    D = encode(P.CACHE, f'{P.REPO}/data/features_v2.parquet')
    if dry:
        FP = json.load(open(f'{P.REPO}/folds.json'))['test_people_per_fold'][0]; te = np.isin(D['g'], FP)
        L = {k: (v[te] if isinstance(v, np.ndarray) else v) for k, v in D.items()}; D = {k: (v[~te] if isinstance(v, np.ndarray) else v) for k, v in D.items()}
        seed = 0
    else:
        assert os.path.exists(f'{HERE}/TEST_OPENED_vote'), 'run via run_test_vote.sh'
        L = encode(f'{P.DATA}/locked/cache', f'{P.DATA}/locked/features_v2_locked.parquet'); seed = 0
        assert not set(np.unique(L['g'])) & set(np.unique(D['g']))
    print(f'train {len(D["y"])} windows / {len(np.unique(D["g"]))} people; test {len(L["y"])} windows / {len(np.unique(L["g"]))} people '
          f'(unmatched test windows {L["unmatched"]}); {time.time() - t0:.0f}s', flush=True)
    PR, best = {}, {}
    PR['B LR'], best['B LR'] = fit_proba(P.LR, D['B'], D['y'], D['g'], L['B']); print('B LR fitted', best['B LR'], flush=True)
    PR['P2b LR'], best['P2b LR'] = fit_proba(P.LR, D['T2b'], D['y'], D['g'], L['T2b']); print('P2b LR fitted', best['P2b LR'], flush=True)
    mr = MiniRocket(D['XM'].shape[1], D['XM'].shape[2], seed=seed).fit(D['XM'])
    PR['P6 MiniRocket'], best['P6 MiniRocket'] = fit_proba((P.LR[0], GRID_WIDE), mr.transform(D['XM']), D['y'], D['g'], mr.transform(L['XM'])); print('P6 fitted', best['P6 MiniRocket'], flush=True)
    sv = GridSearchCV(clone(P.SV[0]), P.SV[1], cv=GroupKFold(3), scoring='balanced_accuracy', n_jobs=-1).fit(D['B'], D['y'], groups=D['g'])
    PR['vote (frozen claim)'] = (PR['B LR'] + PR['P2b LR'] + PR['P6 MiniRocket']) / 3
    out = {'mode': 'dry-run (fold 0 of development)' if dry else 'LOCKED TEST', 'best_params': best, 'n_test': len(L['y']), 'results': {}}
    for k, Pk in PR.items(): out['results'][k] = report(L['y'], L['g'], Pk)
    T = np.array(T14); ps = sv.predict(L['B']).astype(str)
    out['results']['B SVM (reference)'] = P.scores(L['y'], ps) | dict(recall=dict(zip(T14, recall_score(L['y'], ps, labels=T14, average=None).round(3).tolist())))
    v, b = out['results']['vote (frozen claim)']['per_person_bacc'], out['results']['B LR']['per_person_bacc']
    out['vote_vs_B_LR_people_better'] = f'{sum(v[k] > b[k] for k in v)}/{len(v)}'
    json.dump(out, open(f'{P.RES}/{"dryrun_test" if dry else "final_test"}.json', 'w'), indent=1)
    print(f'\n== {out["mode"]} ==')
    for k, r in out['results'].items():
        ci = f' (95% CI acc {r["acc_ci"]}, bacc {r["bacc_ci"]})' if 'acc_ci' in r else ''
        print(f'{k:22s} acc {r["acc"]:.3f}  bacc {r["bacc"]:.3f}  F1 {r["f1"]:.3f}{ci}')
    print('vote better than B LR in', out['vote_vs_B_LR_people_better'], 'people')

if __name__ == '__main__':
    main()

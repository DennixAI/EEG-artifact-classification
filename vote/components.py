"""P1 (LOG.md): one yes/no detector per artifact component, composed into the 14 types; compared with the multiclass SVM.
P1d (svm '... bal' rows) was added after P1a-c failed; p1_components_planned.py is the planned version.
python components.py [--folds=0,1] [--models=lr,svm]   -> components.json + printed table (runs locally)"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE); DATA = f'{REPO}/data'; RES = f'{REPO}/results/vote'
sys.path.insert(0, REPO)
from classify import FEATURES, T14
from compare_v2 import calm_log, NEW
warnings.filterwarnings('ignore')
COMP = ['blink', 'hor_eyem', 'ver_eyem', 'hor_headm', 'ver_headm', 'chew', 'swallow', 'tongue', 'eyebrow']
SETS = {l: {'blink_hor_headm': {'blink', 'hor_headm'}, 'blink_ver_headm': {'blink', 'ver_headm'},
            'blink_eyebrow': {'blink', 'eyebrow'}, 'tongue_eyebrow': {'tongue', 'eyebrow'},
            'swallow_eyebrow': {'swallow', 'eyebrow'}}.get(l, {l}) for l in T14}
M = np.array([[c in SETS[l] for c in COMP] for l in T14], float)          # 14 x 9 membership
LR = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')), {'logisticregression__C': [.001, .01, .1, 1.]})
SV = (make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=0)), {'svc__C': [.1, 1., 10.]})

def tune(spec, X, y, g, scoring):
    m, grid = spec
    return GridSearchCV(clone(m), grid, cv=GroupKFold(3), scoring=scoring, n_jobs=-1).fit(X, y, groups=g).best_estimator_

def compose(P, eps=1e-4):
    """P: n x 9 component probabilities -> n x 14 log-scores of the allowed sets"""
    P = np.clip(P, eps, 1 - eps); return np.log(P) @ M.T + np.log(1 - P) @ (1 - M).T

def scores(y, p):
    return dict(acc=float(accuracy_score(y, p)), bacc=float(balanced_accuracy_score(y, p)), f1=float(f1_score(y, p, average='macro')))

def combo_errors(y, p):
    """errors where the true and predicted types share a component and one is a combination"""
    return int(sum(t != q and (len(SETS[t]) > 1 or len(SETS[q]) > 1) and bool(SETS[t] & SETS[q]) for t, q in zip(y, p)))

def main():
    arg = lambda k, d: next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith(f'--{k}=')), d)
    fold_ids = [int(f) for f in arg('folds', '0,1,2,3,4').split(',')]; models = arg('models', 'lr,svm').split(',')
    W = pd.read_parquet(f'{REPO}/data/features_v2.parquet').reset_index(drop=True)
    X = pd.concat([calm_log(W, FEATURES + NEW), W[['frontal_skew']]], axis=1)
    ok = W.label.isin(T14).to_numpy() & np.isfinite(X).all(1).to_numpy()
    X, y, g = X[ok].reset_index(drop=True), W.label[ok].to_numpy(), W['sub'][ok].to_numpy()
    FP = json.load(open(f'{REPO}/folds.json'))['test_people_per_fold']
    Y = np.array([[c in SETS[l] for c in COMP] for l in y], int)
    pred = {}; folds = []
    print(f'{len(y)} windows, {X.shape[1]} inputs, folds {fold_ids}, models {models}', flush=True)
    for f in fold_ids:
        tr, te = np.where(~np.isin(g, FP[f]))[0], np.where(np.isin(g, FP[f]))[0]; t0 = time.time(); R = {}
        for mname, spec in [('lr', LR), ('svm', SV)]:
            if mname not in models: continue
            multi = tune(spec, X.iloc[tr], y[tr], g[tr], 'balanced_accuracy')
            Pm = multi.predict_proba(X.iloc[te]); Lm = np.log(np.clip(Pm[:, [list(multi.classes_).index(l) for l in T14]], 1e-6, 1))
            Pc = np.column_stack([tune(spec, X.iloc[tr], Y[tr, j], g[tr], 'roc_auc').predict_proba(X.iloc[te])[:, 1] for j in range(len(COMP))])
            Lc = compose(Pc); T = np.array(T14)
            out = {f'{mname} multiclass': multi.predict(X.iloc[te]).astype(str), f'{mname} components': T[Lc.argmax(1)],
                   f'{mname} product': T[(Lm + Lc).argmax(1)]}
            if mname == 'svm':   # P1d, added after P1a-c failed: remove the training frequencies (balanced likelihood ratios)
                Lc_b = Lc - compose(Y[tr].mean(0)[None])
                Lm_b = Lm - np.log(np.array([(y[tr] == l).mean() for l in T14]))
                out |= {'svm multiclass bal': T[Lm_b.argmax(1)], 'svm components bal': T[Lc_b.argmax(1)], 'svm product bal': T[(Lm_b + Lc_b).argmax(1)]}
            for k, p in out.items():
                pred.setdefault(k, np.empty(len(y), object))[te] = p
                R[k] = scores(y[te], p) | dict(combo_err=combo_errors(y[te], p))
        folds.append(dict(fold=f, test_people=FP[f], results=R))
        print(f'fold {f} ({time.time() - t0:.0f}s): ' + ' | '.join(f'{k} bacc {v["bacc"]:.3f}' for k, v in R.items()), flush=True)
        json.dump(dict(folds=folds), open(f'{RES}/components.json', 'w'), indent=1)
    te = np.isin(g, [p for f in fold_ids for p in FP[f]]); summary = {}
    for k, p in pred.items():
        fb = [fo['results'][k]['bacc'] for fo in folds]; fa = [fo['results'][k]['acc'] for fo in folds]
        rec = dict(zip(T14, recall_score(y[te], p[te].astype(str), labels=T14, average=None).round(3).tolist()))
        summary[k] = dict(acc=float(np.mean(fa)), acc_sd=float(np.std(fa)), bacc=float(np.mean(fb)),
                          f1=float(np.mean([fo['results'][k]['f1'] for fo in folds])),
                          combo_err=int(sum(fo['results'][k]['combo_err'] for fo in folds)), recall=rec)
    print(f'\n{"model":18s} {"acc":>12s} {"bacc":>6s} {"F1":>6s} {"combo err":>9s}  tongue swallow t+eb s+eb  eyebrow blink ver_eyem')
    for k, s in summary.items():
        r = s['recall']
        print(f'{k:18s} {s["acc"]:.3f}±{s["acc_sd"]:.3f} {s["bacc"]:.3f} {s["f1"]:.3f} {s["combo_err"]:9d}  '
              f'{r["tongue"]:.2f}   {r["swallow"]:.2f}    {r["tongue_eyebrow"]:.2f} {r["swallow_eyebrow"]:.2f}  {r["eyebrow"]:.2f}    {r["blink"]:.2f}  {r["ver_eyem"]:.2f}')
    for mname in models:
        base = [fo['results'][f'{mname} multiclass']['bacc'] for fo in folds]
        for v in [k[len(mname) + 1:] for k in pred if k.startswith(mname + ' ') and k != f'{mname} multiclass']:
            d = np.array([fo['results'][f'{mname} {v}']['bacc'] for fo in folds]) - base
            print(f'{mname} {v} vs multiclass: bacc {d.mean():+.3f}, better in {(d > 0).sum()}/{len(d)} folds  {np.round(d, 3).tolist()}')
    json.dump(dict(folds=folds, summary=summary), open(f'{RES}/components.json', 'w'), indent=1)

if __name__ == '__main__':
    main()

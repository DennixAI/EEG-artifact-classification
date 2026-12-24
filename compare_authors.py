"""Comparison with the PhysioMotion authors: our feature-based models scored the authors' way on the authors' windows.
Authors (model_M.py): 14 artifact types, close_base/open_base dropped, outer GroupKFold(5) by person, inner GroupKFold(3)
for tuning, all windows used (class weights, no subsampling), score = mean over outer folds of accuracy (79.7 % reported).
Here: same windows (windows_authors.py), same fold scheme, but on our 20 development people only (they used all 30).
python compare_authors.py [path to windows_authors.csv.gz]   -> results/compare_authors.json + printed table"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from classify import FEATURES, MODELS, T14, fit
warnings.filterwarnings('ignore')
COLS = FEATURES + ['frontal_skew']

def inputs(W):
    """as classify.inputs: log(measure / median of the run's eyes-open rest windows), the person's if the run has < 20"""
    X = []
    for (s, r), g in W.groupby(['sub', 'run']):
        calm = g[g.label == 'open_base']
        if len(calm) < 20: calm = W[(W['sub'] == s) & (W.label == 'open_base')]
        x = np.log(g[FEATURES] / calm[FEATURES].median()); x['frontal_skew'] = g.frontal_skew; X.append(x)
    return pd.concat(X).loc[W.index]

def main(path):
    A = pd.read_csv(path); out = {}
    for win_s in sorted(A.win_s.unique(), reverse=True):
        V = A[A.win_s == win_s].reset_index(drop=True); V[COLS] = inputs(V)
        m = V.label.isin(T14) & np.isfinite(V[COLS]).all(1); X, y, g = V.loc[m, COLS], V.loc[m, 'label'].to_numpy(), V.loc[m, 'sub'].to_numpy()
        folds = list(GroupKFold(5).split(X, y, g))
        print(f'== {win_s:.0f}-s windows: {len(y)} windows, {len(np.unique(g))} people, counts {pd.Series(y).value_counts().to_dict()}', flush=True)
        R = {}
        for name in MODELS:
            t = time.time(); pred = np.empty(len(y), object); sc = {'acc': [], 'bacc': [], 'f1_macro': []}
            for tr, te in folds:
                mdl, _ = fit(name, X.iloc[tr], y[tr], g[tr]); pred[te] = mdl.predict(X.iloc[te]); p = pred[te].astype(str)
                sc['acc'].append(accuracy_score(y[te], p)); sc['bacc'].append(balanced_accuracy_score(y[te], p))
                sc['f1_macro'].append(f1_score(y[te], p, average='macro'))
            p = pred.astype(str)
            R[name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in sc.items()}
            R[name]['folds'] = {k: [float(x) for x in v] for k, v in sc.items()}
            R[name]['recall'] = dict(zip(T14, recall_score(y, p, labels=T14, average=None).round(3).tolist()))
            R[name]['confusion'] = confusion_matrix(y, p, labels=T14).tolist()
            print(f'  {name:20s} acc {R[name]["acc"][0]:.3f}±{R[name]["acc"][1]:.3f}  bacc {R[name]["bacc"][0]:.3f}  '
                  f'macro F1 {R[name]["f1_macro"][0]:.3f}  {time.time() - t:.0f}s', flush=True)
        out[f'{win_s:.0f}s'] = dict(n=len(y), people=len(np.unique(g)), counts=pd.Series(y).value_counts().to_dict(), results=R)
        os.makedirs(f'{HERE}/results', exist_ok=True); json.dump(out, open(f'{HERE}/results/compare_authors.json', 'w'), indent=1)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/data/windows_authors.csv.gz')

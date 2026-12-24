"""Score the measure sets of DESIGN.md on the authors' 3-s windows: 14 types, GroupKFold(5) by person, dev people only.
A = original 23, B = A + 8 new tongue/swallow measures, C = 295 generic band RMS, D = A without calm normalisation.
python compare_v2.py [data/features_v2.parquet]   -> results/compare_v2.json + printed table"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from classify import FEATURES, MODELS, T14, fit
warnings.filterwarnings('ignore')
NEW = ['low_delta', 'low_vs_pole_delta', 'low_vs_top_delta', 'delta_field_share', 'low_fast', 'low_vs_temple_fast', 'fast_burst', 'fast_burst_len']

def calm_log(W, cols):
    """log(measure / median of the run's eyes-open rest windows), the person's if the run has < 20"""
    X = []
    for (s, r), g in W.groupby(['sub', 'run']):
        calm = g[g.label == 'open_base']
        if len(calm) < 20: calm = W[(W['sub'] == s) & (W.label == 'open_base')]
        X.append(np.log(g[cols] / calm[cols].median()))
    return pd.concat(X).loc[W.index]

def main(path):
    W = pd.read_parquet(path).reset_index(drop=True); G = [c for c in W.columns if c.startswith('g_')]
    sets = {'A original 23': pd.concat([calm_log(W, FEATURES), W[['frontal_skew']]], axis=1),
            'B original + 8 new': pd.concat([calm_log(W, FEATURES + NEW), W[['frontal_skew']]], axis=1),
            'C generic 295': calm_log(W, G),
            'D original, no calibration': pd.concat([np.log(W[FEATURES]), W[['frontal_skew']]], axis=1)}
    m = W.label.isin(T14).to_numpy(); out = {}
    for name, X in sets.items():
        ok = m & np.isfinite(X).all(1).to_numpy(); Xs, y, g = X[ok], W.label[ok].to_numpy(), W['sub'][ok].to_numpy()
        FP = json.load(open(f'{HERE}/folds.json'))['test_people_per_fold']; folds = [(np.where(~np.isin(g, p))[0], np.where(np.isin(g, p))[0]) for p in FP]; R = {}
        print(f'== {name}: {Xs.shape[1]} inputs, {len(y)} windows, {len(np.unique(g))} people', flush=True)
        for model in ['Chance', 'Logistic regression', 'SVM']:
            t = time.time(); pred = np.empty(len(y), object); sc = {'acc': [], 'bacc': [], 'f1_macro': []}
            for tr, te in folds:
                mdl, _ = fit(model, Xs.iloc[tr], y[tr], g[tr]); p = mdl.predict(Xs.iloc[te]).astype(str); pred[te] = p
                sc['acc'].append(accuracy_score(y[te], p)); sc['bacc'].append(balanced_accuracy_score(y[te], p)); sc['f1_macro'].append(f1_score(y[te], p, average='macro'))
            rec = dict(zip(T14, recall_score(y, pred.astype(str), labels=T14, average=None).round(3).tolist()))
            R[model] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in sc.items()} | {'folds': sc, 'recall': rec}
            print(f'  {model:20s} acc {R[model]["acc"][0]:.3f}±{R[model]["acc"][1]:.3f}  bacc {R[model]["bacc"][0]:.3f}  '
                  f'F1 {R[model]["f1_macro"][0]:.3f}  tongue {rec["tongue"]:.2f}  swallow {rec["swallow"]:.2f}  {time.time() - t:.0f}s', flush=True)
        out[name] = dict(inputs=Xs.shape[1], n=len(y), results=R)
        os.makedirs(f'{HERE}/results', exist_ok=True); json.dump(out, open(f'{HERE}/results/compare_v2.json', 'w'), indent=1, default=float)

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/data/features_v2.parquet')

"""Artefact-type classifiers on PhysioMotion windows (from prep.py).
python classify.py dev [layout ...]   -> participant-grouped 5-fold CV on the 20 development participants
python classify.py test   -> train on the 20, test once on the 10 locked participants (not run yet; run once only)
Env WINDOWS = path to windows.csv.gz (default data/windows.csv.gz); OUT = output folder (default results/)."""
import glob, json, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get('OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.join(HERE, 'results')); SEED = 0
MEASURES = ['frontal_amplitude', 'left_right_eyes', 'temporal_fast', 'frontal_fast', 'slow_power', 'left_right_slow', 'front_back_slow']
REGIONS = ['front', 'left', 'right', 'centre', 'back']
FEATURES = MEASURES + [f'{b}_{r}' for b in ('eyes', 'fast', 'slow') for r in REGIONS]
EYE, HEAD = ['blink', 'hor_eyem', 'ver_eyem'], ['hor_headm', 'ver_headm']
SINGLE = {'close_base': 'rest', 'blink': 'blink', 'hor_eyem': 'eyes left-right', 'ver_eyem': 'eyes up-down',
          'hor_headm': 'head turn', 'ver_headm': 'head nod', 'chew': 'jaw clench', 'eyebrow': 'eyebrow raise'}
T14 = ['blink', 'hor_eyem', 'ver_eyem', 'hor_headm', 'ver_headm', 'chew', 'swallow', 'tongue', 'eyebrow',
       'blink_hor_headm', 'blink_ver_headm', 'blink_eyebrow', 'tongue_eyebrow', 'swallow_eyebrow']
TASKS = {  # dataset label -> class
    'T8': SINGLE,                                                                         # main: rest + 7 types present in (almost) every person
    'T4': {'close_base': 'rest', **{k: 'eye' for k in EYE}, **{k: 'head' for k in HEAD}, 'chew': 'jaw'},   # broad, as in the consumer-device dataset
    'T7': {k: k for k in ['blink', 'hor_eyem', 'ver_eyem', 'hor_headm', 'ver_headm', 'chew', 'swallow']},   # 7-type comparison set
    'T14': {k: k for k in T14}}                                                           # the dataset authors' 14 types (comparison, full cap only)
LAYOUTS = {'cap': list(TASKS), 'six': ['T8', 'T4', 'T7'], 'muse': ['T8', 'T4', 'T7']}
CAP = int(os.environ.get('CAP', 80))   # at most CAP training windows per person and class

def find(): return os.environ.get('WINDOWS') or (glob.glob('/kaggle/input/**/windows.csv.gz', recursive=True) + [f'{HERE}/data/windows.csv.gz'])[0]
def split(): return json.load(open(os.environ.get('SPLIT') or (glob.glob('/kaggle/input/**/split.json', recursive=True) + [f'{HERE}/split.json'])[0]))

def inputs(W):
    """log(measure / calm level); calm = median over the run's eyes-open rest windows (the person's, if the run has < 20)"""
    X = []
    for (s, r), g in W.groupby(['sub', 'run']):
        calm = g[g.label == 'open_base']
        if len(calm) < 20: calm = W[(W['sub'] == s) & (W.label == 'open_base')]
        x = np.log(g[FEATURES] / calm[FEATURES].median()); x['frontal_skew'] = g.frontal_skew; X.append(x)
    return pd.concat(X).loc[W.index]

class Rule(BaseEstimator, ClassifierMixin):
    """Baseline rule: the type is decided by the detection measure that rose the most"""
    def fit(self, X, y):
        self.m_ = [m for m in MEASURES if m in X]; top = X[self.m_].idxmax(axis=1); self.map_ = pd.crosstab(top, y).idxmax(axis=1).to_dict()
        self.default_ = pd.Series(y).mode()[0]; self.classes_ = np.unique(y); return self
    def predict(self, X): return X[self.m_].idxmax(axis=1).map(self.map_).fillna(self.default_).to_numpy()

MODELS = {'Chance': (DummyClassifier(strategy='stratified', random_state=SEED), None),
          'Rule (main measure)': (Rule(), None),
          'Logistic regression': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced')), {'logisticregression__C': [.001, .01, .1, 1.]}),
          'SVM': (make_pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced')), {'svc__C': [.1, 1., 10.]}),
          'Random forest': (RandomForestClassifier(n_estimators=300, max_features='sqrt', class_weight='balanced_subsample', n_jobs=-1, random_state=SEED), {'min_samples_leaf': [5, 20]})}

def cap(idx, y, g, rng):
    """training subsample: at most CAP windows per person and type (test windows are never subsampled)"""
    keep = []
    for (p, c), i in pd.Series(idx).groupby([g, y]).groups.items():
        i = np.asarray(idx)[np.asarray(list(i))]; keep += list(rng.choice(i, CAP, replace=False) if len(i) > CAP else i)
    return np.sort(np.asarray(keep, dtype=int))

def fit(name, X, y, g):
    model, grid = MODELS[name]
    if grid is None: return clone(model).fit(X, y), '-'
    s = GridSearchCV(clone(model), grid, cv=GroupKFold(3), scoring='balanced_accuracy', n_jobs=-1).fit(X, y, groups=g)
    return s.best_estimator_, str(s.best_params_)

def per_person(y, p, g): return {int(k): float(balanced_accuracy_score(y[g == k], p[g == k])) for k in np.unique(g)}

def boot(d, n=2000, seed=0):
    v = np.array(list(d.values())); r = np.random.default_rng(seed); b = [v[r.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

def data(W, task, subs):
    cols = [c for c in FEATURES + ['frontal_skew'] if W[c].notna().any()]          # six sensors: no centre region (the centre region has no Cz)
    m = W.label.isin(list(TASKS[task])) & W['sub'].isin(subs); X = W.loc[m, cols]; ok = np.isfinite(X).all(1)
    return X[ok], W.loc[m, 'label'][ok].map(TASKS[task]).to_numpy(), W.loc[m, 'sub'][ok].to_numpy()

def run(mode, only=None):
    sp = split(); W = pd.read_csv(find()); out = {}
    for lay, tasks in LAYOUTS.items():
        if only and lay not in only: continue
        V = W[W.layout == lay].reset_index(drop=True); V[FEATURES + ['frontal_skew']] = inputs(V)
        for task in tasks:
            labels = sorted(set(TASKS[task].values()))
            if mode == 'dev':
                X, y, g = data(V, task, sp['dev']); folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
            else:
                Xa, ya, ga = data(V, task, sp['dev']); Xb, yb, gb = data(V, task, sp['locked'])
                X, y, g = pd.concat([Xa, Xb]), np.r_[ya, yb], np.r_[ga, gb]; n = len(ya); folds = [(np.arange(n), np.arange(n, len(y)))]
            print(f'== {lay} {task}: {len(y)} windows, {len(np.unique(g))} people, counts {pd.Series(y).value_counts().to_dict()}', flush=True)
            R = {}
            for name in MODELS:
                t = time.time(); pred = np.empty(len(y), object); folds_ba, params = [], []
                for k, (tr, te) in enumerate(folds):
                    tr = cap(tr, y[tr], g[tr], np.random.default_rng(SEED + k)); m, p = fit(name, X.iloc[tr], y[tr], g[tr])
                    pred[te] = m.predict(X.iloc[te]); folds_ba.append(float(balanced_accuracy_score(y[te], pred[te]))); params.append(p)
                te = np.concatenate([f[1] for f in folds]); pp = per_person(y[te], pred[te].astype(str), g[te])
                R[name] = dict(folds=folds_ba, mean=float(np.mean(folds_ba)), people=pp, people_ci=boot(pp), params=params,
                               confusion=confusion_matrix(y[te], pred[te].astype(str), labels=labels).tolist())
                print(f'  {name:20s} balanced accuracy {np.mean(folds_ba):.3f} (folds {np.round(folds_ba, 3).tolist()}) people {boot(pp)[1]:.3f}-{boot(pp)[2]:.3f}  {params[-1]}  {time.time() - t:.0f}s', flush=True)
            out[f'{lay} {task}'] = dict(chance=1 / len(labels), labels=labels, n=len(y), results=R)
            json.dump(out, open(f'{OUT}/{mode}{"_" + "_".join(only) if only else ""}.json', 'w'), indent=1)      # saved after every task

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or None)

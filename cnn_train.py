"""CNN-Transformer on the authors' 3-s windows, same 14 types and the same person folds as the SVM (folds.json).
Run on a GPU (a Kaggle T4 was used); input = the 125 Hz copies written by prep.py to data/raw125 and data/events
(59 sensors, average reference, microvolts).
Development people only. Three variants:
  replica        - the authors' CNNTransformerModel (model_M.py), their class weights, Adam, 20 epochs, patience 5,
                   learning rate picked from (3e-5, 1e-4, 3e-4) on validation people (instead of their 30-trial hyperopt).
  conformer      - improved: temporal conv -> spatial conv over all sensors -> pooling -> 2-layer transformer on time
                   tokens; AdamW, cosine schedule, label smoothing, amplitude/noise augmentation, 40 epochs, patience 10.
  conformer_cal  - conformer with per-person calibration: each sensor divided by its RMS in the run's eyes-open rest
                   (the same information the SVM's calm normalisation uses).
Early stopping uses 3 held-out training people (proper). For the replica we also log the test score at the epoch with
the lowest *test* loss, which is how the authors' final training selects (val_loader=test_loader), to size that bias.
Writes cnn_results.json after every fold (checkpoint)."""
import glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
OUT = os.environ.get('OUT', '/kaggle/working' if os.path.isdir('/kaggle/working') else 'results')
FS, WIN, STEP = 125, 375, 187
T14 = ['blink', 'hor_eyem', 'ver_eyem', 'hor_headm', 'ver_headm', 'chew', 'swallow', 'tongue', 'eyebrow',
       'blink_hor_headm', 'blink_ver_headm', 'blink_eyebrow', 'tongue_eyebrow', 'swallow_eyebrow']
LBL = {l: i for i, l in enumerate(T14)}
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def find(pattern): return sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True) or glob.glob(os.environ.get('DATA', 'data') + f'/**/{pattern}', recursive=True))

def author_windows(E, n):
    """the authors' rule at 125 Hz: one segment per start time, first window at the start, then step while inside"""
    rows = []
    for st, g in E.sort_values('start', kind='stable').groupby('start', sort=True):
        f = g.iloc[0]; s0, s1 = int(f.start * FS), int(f.stop * FS); cur = s0; rows.append((cur, f.label))
        while cur + WIN <= s1:
            cur += STEP
            if cur + WIN > s1: break
            rows.append((cur, f.label))
    return [(s, l) for s, l in rows if s + WIN <= n]

def load(people):
    X, Xc, y, g = [], [], [], []
    global DROPPED; DROPPED = {}
    files = {os.path.basename(p)[:-4]: p for p in find('raw125/*.npz')}
    evs = {os.path.basename(p)[:-4]: p for p in find('events/*.csv')}
    for s in people:
        per_run = []
        for r in range(1, 7):
            k = f'sub{s}_run{r:02d}'
            if k not in files: continue
            x = np.load(files[k])['x'].astype(np.float32); W = author_windows(pd.read_csv(evs[k]), x.shape[1])
            fin = lambda a: bool(np.isfinite(x[:, a:a + WIN]).all())
            rest = [x[:, a:a + WIN] for a, l in W if l == 'open_base' and fin(a)]
            rms = np.median(np.sqrt(np.mean(np.stack(rest) ** 2, -1)), 0) if rest else None
            per_run.append((x, W, rms, len(rest)))
        pooled = np.median(np.stack([r for _, _, r, _ in per_run if r is not None]), 0)
        floor = lambda c: np.maximum(c, 1e-3 * np.median(c) + 1e-6)
        for x, W, rms, nrest in per_run:
            c = floor(rms if (rms is not None and nrest >= 20) else pooled)
            for a, l in W:
                if l in LBL and not np.isfinite(x[:, a:a + WIN]).all(): DROPPED[l] = DROPPED.get(l, 0) + 1; continue
                if l in LBL:
                    w = x[:, a:a + WIN]; X.append(w.astype(np.float16)); Xc.append((w / c[:, None]).astype(np.float16)); y.append(LBL[l]); g.append(s)
    return np.stack(X), np.stack(Xc), np.array(y), np.array(g)

class Replica(nn.Module):
    """model_M.CNNTransformerModel, unchanged"""
    def __init__(self, n_cls, filters=(8, 16, 32, 64, 128), nhead=8, ff=1024, layers=1):
        super().__init__(); convs, i = [], 1
        for o in filters: convs.append(nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))); i = o
        self.cnn = nn.Sequential(*convs)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(filters[-1], nhead, ff, 0.1, 'relu', batch_first=True), layers)
        self.fc1, self.fc2, self.drop, self.out = nn.Linear(filters[-1], 100), nn.Linear(100, 100), nn.Dropout(.5), nn.Linear(100, n_cls)
    def forward(self, x):
        x = self.cnn(x.unsqueeze(1)).flatten(2).transpose(1, 2); x = self.tr(x).mean(1)
        return self.out(self.drop(torch.relu(self.fc2(torch.relu(self.fc1(x))))))

class Conformer(nn.Module):
    """temporal filters -> spatial filters over all sensors -> pooling -> transformer over time tokens"""
    def __init__(self, n_cls, n_ch=59, f=40, d=64, layers=2, nhead=4):
        super().__init__()
        self.temporal = nn.Conv2d(1, f, (1, 25), padding=(0, 12))
        self.spatial = nn.Sequential(nn.Conv2d(f, f, (n_ch, 1)), nn.BatchNorm2d(f), nn.ELU(), nn.AvgPool2d((1, 25), (1, 10)), nn.Dropout(.3))
        self.proj = nn.Linear(f, d); self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, nhead, 4 * d, .2, 'gelu', batch_first=True, norm_first=True), layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(.3), nn.Linear(d, n_cls))
    def forward(self, x):
        x = self.spatial(self.temporal(x.unsqueeze(1))).squeeze(2).transpose(1, 2)   # (B, tokens, f)
        x = self.proj(x); x = x + self.pos[:, :x.shape[1]]
        return self.head(self.tr(x).mean(1))

SETTINGS = {
    'replica': dict(model=Replica, data='raw', scale=1.0, lr_grid=(3e-5, 1e-4, 3e-4), lr=1e-4, wd=1e-5, bs=128, epochs=20, patience=5, smooth=0.0, aug=False, opt='adam'),
    'conformer': dict(model=Conformer, data='raw', scale=1 / 50, lr_grid=(3e-4, 1e-3), lr=1e-3, wd=1e-2, bs=128, epochs=40, patience=10, smooth=0.1, aug=True, opt='adamw', amp=True),
    'conformer_cal': dict(model=Conformer, data='cal', scale=1.0, lr_grid=(3e-4, 1e-3), lr=1e-3, wd=1e-2, bs=128, epochs=40, patience=10, smooth=0.1, aug=True, opt='adamw', amp=True)}

def weights(y):
    c = np.maximum(np.bincount(y, minlength=len(T14)), 1).astype(np.float32); return torch.tensor(c.max() / c, device=DEV)   # authors' max-normalised inverse frequency

def batches(X, y, idx, bs, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]; yield torch.from_numpy(X[j].astype(np.float32)).to(DEV), torch.from_numpy(y[j]).to(DEV)

def evaluate(model, X, y, idx, scale, crit, amp=False):
    model.eval(); P, L = [], 0.0
    with torch.no_grad(), torch.autocast(DEV.type, enabled=amp and DEV.type == 'cuda'):
        for xb, yb in batches(X, y, idx, 512, False, None):
            o = model(xb * scale).float(); L += float(crit(o, yb)) * len(yb); P.append(o.argmax(1).cpu().numpy())
    return L / len(idx), np.concatenate(P)

def train_fold(name, S, X, y, tr, va, te, seed):
    print(f'    lr {S["lr"]}', flush=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = S['model'](len(T14)).to(DEV); crit = nn.CrossEntropyLoss(weight=weights(y[tr]), label_smoothing=S['smooth'])
    opt = (torch.optim.Adam if S['opt'] == 'adam' else torch.optim.AdamW)(model.parameters(), lr=S['lr'], weight_decay=S['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, S['epochs']) if S['opt'] == 'adamw' else None
    amp = S.get('amp', False) and DEV.type == 'cuda'; scaler = torch.amp.GradScaler(enabled=amp); best = (np.inf, None); best_test = (np.inf, None); wait = 0; log = []
    for ep in range(S['epochs']):
        model.train(); t = time.time(); tls, tn = 0.0, 0
        for xb, yb in batches(X, y, tr, S['bs'], True, rng):
            xb = xb * S['scale']
            if S['aug']: xb = xb * torch.empty(len(xb), 1, 1, device=DEV).uniform_(.8, 1.2) + .05 * torch.randn_like(xb) * xb.std()
            with torch.autocast(DEV.type, enabled=amp and DEV.type == 'cuda'): loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tls += float(loss) * len(yb); tn += len(yb)
        if sched: sched.step()
        vl, _ = evaluate(model, X, y, va, S['scale'], crit, amp); tl, tp = evaluate(model, X, y, te, S['scale'], crit, amp)
        log.append(dict(epoch=ep + 1, val_loss=round(vl, 4), test_loss=round(tl, 4), test_acc=round(float(accuracy_score(y[te], tp)), 4)))
        print(f'    {name} seed {seed} ep {ep + 1:2d} train {tls / tn:.3f} val {vl:.3f} test {tl:.3f} acc {log[-1]["test_acc"]:.3f} {time.time() - t:.0f}s', flush=True)
        vl = vl if np.isfinite(vl) else np.inf; tl = tl if np.isfinite(tl) else np.inf; last = tp
        if tl < best_test[0] or best_test[1] is None: best_test = (min(tl, best_test[0]), tp)
        if vl < best[0] or best[1] is None: best = (min(vl, best[0]), tp); wait = 0 if vl < np.inf else wait + 1
        else:
            wait += 1
            if wait >= S['patience']: break
    return best[1], best_test[1], log, best[0]

def metrics(yt, yp):
    return dict(acc=float(accuracy_score(yt, yp)), bacc=float(balanced_accuracy_score(yt, yp)), f1_macro=float(f1_score(yt, yp, average='macro')))

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    FP = json.load(open((find('folds.json') + [f'{here}/folds.json'])[0]))['test_people_per_fold']
    sp = json.load(open((find('split.json') + [f'{here}/split.json'])[0]))
    people = sorted({p for f in FP for p in f}); assert not set(people) & set(sp['locked']), 'locked people must not be read'
    variants = [v for v in sys.argv[1:] if v in SETTINGS] or list(SETTINGS); seeds = int(next((a[8:] for a in sys.argv[1:] if a.startswith('--seeds=')), os.environ.get('SEEDS', 1)))
    t0 = time.time(); Xr, Xc, y, g = load(people)
    print(f'dropped non-finite windows: {DROPPED}', flush=True)
    q = np.abs(Xr[::7].astype(np.float32)).max(axis=(1, 2)); print('per-window max |uV| percentiles 50/90/99/100:', np.percentile(q, [50, 90, 99, 100]).round(1).tolist(), flush=True); print(f'loaded {len(y)} windows, {len(np.unique(g))} people, {Xr.shape}, {time.time() - t0:.0f}s, device {DEV}', flush=True)
    res = {}
    for name in variants:
        S = dict(SETTINGS[name], **({'epochs': int(os.environ['EPOCHS'])} if os.environ.get('EPOCHS') else {})); X = Xc if S['data'] == 'cal' else Xr; R = dict(folds=[], logs=[])
        pred = np.full((seeds, len(y)), -1); pred_test_sel = np.full((seeds, len(y)), -1)
        for k, test_p in enumerate(FP):
            te = np.where(np.isin(g, test_p))[0]; trp = sorted(set(people) - set(test_p))
            val_p = list(np.random.default_rng(100 + k).choice(trp, 3, replace=False))
            va = np.where(np.isin(g, val_p))[0]; tr = np.where(np.isin(g, trp) & ~np.isin(g, val_p))[0]
            tried = {lr: train_fold(name, dict(S, lr=lr), X, y, tr, va, te, seed=0) for lr in S['lr_grid']}
            lr = min(tried, key=lambda r: tried[r][3]); Sk = dict(S, lr=lr)
            for s in range(seeds):
                p, pt, log, _ = tried[lr] if s == 0 else train_fold(name, Sk, X, y, tr, va, te, seed=s); pred[s, te] = p; pred_test_sel[s, te] = pt
                R['logs'].append(dict(fold=k, seed=s, lr=lr, lr_val_loss={str(r): float(v[3]) for r, v in tried.items()}, val_people=[int(v) for v in val_p], log=log))
            R['folds'].append(dict(fold=k, test_people=test_p, proper=[metrics(y[te], pred[s, te]) for s in range(seeds)],
                                   test_selected=[metrics(y[te], pred_test_sel[s, te]) for s in range(seeds)]))
            print(f'  {name} fold {k}: proper acc {np.mean([m["acc"] for m in R["folds"][-1]["proper"]]):.3f}  '
                  f'test-selected acc {np.mean([m["acc"] for m in R["folds"][-1]["test_selected"]]):.3f}', flush=True)
            res[name] = R; json.dump(res, open(f'{OUT}/cnn_results.json', 'w'), indent=1)
        for key, P in [('proper', pred), ('test_selected', pred_test_sel)]:
            fm = {m: [float(np.mean([f[key][s][m] for s in range(seeds)])) for f in R['folds']] for m in ('acc', 'bacc', 'f1_macro')}
            R[key + '_mean_over_folds'] = {m: [float(np.mean(v)), float(np.std(v))] for m, v in fm.items()}   # mean, sd over the 5 folds
            R[key + '_recall'] = dict(zip(T14, recall_score(y, P[0], labels=range(len(T14)), average=None).round(3).tolist()))
        print(f'== {name}: proper acc {R["proper_mean_over_folds"]["acc"][0]:.3f} bacc {R["proper_mean_over_folds"]["bacc"][0]:.3f} '
              f'f1 {R["proper_mean_over_folds"]["f1_macro"][0]:.3f} | test-selected acc {R["test_selected_mean_over_folds"]["acc"][0]:.3f} '
              f'| {time.time() - t0:.0f}s', flush=True)
        res[name] = R; json.dump(res, open(f'{OUT}/cnn_results.json', 'w'), indent=1)
    print('done', flush=True)

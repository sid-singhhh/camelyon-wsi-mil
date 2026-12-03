import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

p = argparse.ArgumentParser()
p.add_argument("--manifest", default="manifest.csv")
p.add_argument("--feats", default="feats")
p.add_argument("--out", default="results_cv")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"

class MIL(nn.Module):
    def __init__(s, d_in, kind, d=512, h=256):
        super().__init__()
        s.kind = kind
        s.fc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.25))
        s.V, s.U, s.w, s.cls = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1), nn.Linear(d, 1)
    def forward(s, x):
        h = s.fc(x)
        if s.kind == "attn":
            att = torch.softmax(s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1), 0)
            z = (att.unsqueeze(-1) * h).sum(0)
        elif s.kind == "mean":
            z = h.mean(0)
        else:
            z = h.max(0).values
        return s.cls(z).squeeze()

df = pd.read_csv(a.manifest)
bags = {}
for r in df.itertuples():
    f = f"{a.feats}/{r.slide_id}.pt"
    if os.path.exists(f):
        d = torch.load(f); bags[r.slide_id] = (d["f20"], d["f10"])
df = df[df.slide_id.isin(bags)]
tr = df[df.split == "train"].reset_index(drop=True)
te = df[df.split == "test"].reset_index(drop=True)
print(len(tr), "train slides,", len(te), "test slides", flush=True)

def getx(sid, feat):
    f20, f10 = bags[sid]
    return (f20 if feat == "20x" else torch.cat([f20, f10], 1)).to(dev).float()

@torch.no_grad()
def predict(m, feat, ids):
    m.eval()
    return np.array([torch.sigmoid(m(getx(s, feat))).item() for s in ids])

def fit(kind, feat, ids, ys, epochs, seed, val=None):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = MIL(2048 if feat == "20x" else 4096, kind).to(dev)
    opt = torch.optim.Adam(m.parameters(), 2e-4, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(); curve = []
    for ep in range(epochs):
        m.train()
        for i in rng.permutation(len(ids)):
            loss = lossf(m(getx(ids[i], feat)), torch.tensor(float(ys[i]), device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            curve.append(roc_auc_score(val[1], predict(m, feat, val[0])))
    return m, curve

ids, ys = tr.slide_id.tolist(), tr.label.values
y = te.label.values
configs = [("attn", "20x"), ("attn", "20x+10x"), ("mean", "20x"), ("max", "20x")]
skf = StratifiedKFold(a.folds, shuffle=True, random_state=0)
rows = []
for kind, feat in configs:
    tag, t0 = f"{kind}_{feat}", time.time()
    curves = []
    for k, (i_tr, i_va) in enumerate(skf.split(ids, ys)):
        _, c = fit(kind, feat, [ids[i] for i in i_tr], ys[i_tr], a.epochs, k,
                   val=([ids[i] for i in i_va], ys[i_va]))
        curves.append(c)
    curves = np.array(curves)                      # folds x epochs
    mean_curve = curves.mean(0)
    best = int(mean_curve.argmax()) + 1            # epoch count chosen on validation folds only
    cv_auc = curves[:, best - 1]
    preds = {}
    for seed in range(a.seeds):
        m, _ = fit(kind, feat, ids, ys, best, 100 + seed)
        preds[seed] = predict(m, feat, te.slide_id.tolist())   # test set touched once per seed
    aucs = [roc_auc_score(y, preds[s]) for s in preds]
    accs = [accuracy_score(y, preds[s] > 0.5) for s in preds]
    ens = np.mean([preds[s] for s in preds], 0)
    pd.DataFrame({"slide_id": te.slide_id, "y": y, **{f"p_s{s}": preds[s] for s in preds},
                  "p_mean": ens}).to_csv(f"{a.out}/preds_{tag}.csv", index=False)
    json.dump({"tag": tag, "epochs": best, "cv_curve": mean_curve.tolist(), "cv_auc": cv_auc.tolist(),
               "test_auc": aucs, "test_acc": accs, "ens_auc": roc_auc_score(y, ens)},
              open(f"{a.out}/{tag}.json", "w"))
    rows.append(dict(config=tag, epochs=best, cv_auc=f"{cv_auc.mean():.3f}+/-{cv_auc.std():.3f}",
                     test_auc=f"{np.mean(aucs):.3f}+/-{np.std(aucs):.3f}",
                     test_acc=f"{np.mean(accs):.3f}", ens_auc=f"{roc_auc_score(y, ens):.3f}"))
    print(rows[-1], f"| {(time.time() - t0) / 60:.1f} min", flush=True)
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(f"{a.out}/summary.csv", index=False)

import os, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
dev = "cuda"; os.makedirs("results_tile", exist_ok=True)
df = pd.read_csv("manifest.csv")
tr = df[df.split == "train"].reset_index(drop=True); te = df[df.split == "test"].reset_index(drop=True)
F = {s: torch.load(f"feats/{s}.pt") for s in tr.slide_id}
ids, ys = tr.slide_id.tolist(), tr.label.values

def train_tile(slides, seed=0):
    X = torch.cat([F[s]["f20"] for s in slides]); Y = torch.cat([F[s]["labels"] for s in slides]).float()
    mu, sd = X.float().mean(0), X.float().std(0) + 1e-6
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=((Y == 0).sum() / (Y == 1).sum()).to(dev))
    for ep in range(10):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(perm), 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad(); lossf(m(((X[idx].float() - mu) / sd).to(dev)).squeeze(1), Y[idx].to(dev)).backward(); opt.step()
    return m.eval(), mu, sd

@torch.no_grad()
def tile_probs(model, f):
    m, mu, sd = model
    return torch.cat([torch.sigmoid(m(((f[i:i + 16384].float() - mu) / sd).to(dev)).squeeze(1)).cpu()
                      for i in range(0, len(f), 16384)]).numpy()

NAMES = ["max", "top5", "top20", "mean", "frac>0.5", "frac>0.9"]
def sfeat(p, k=1):                      # k=4 when tiles are 4x denser, so top-k covers the same area
    s = np.sort(p)[::-1]
    return [s[0], s[:5 * k].mean(), s[:20 * k].mean(), p.mean(), (p > 0.5).mean(), (p > 0.9).mean()]

oof = {}                                # out-of-fold tile probabilities for training slides
for tri, vai in StratifiedKFold(5, shuffle=True, random_state=0).split(ids, ys):
    mdl = train_tile([ids[i] for i in tri])
    for i in vai: oof[ids[i]] = sfeat(tile_probs(mdl, F[ids[i]]["f20"]))
Xtr = np.array([oof[s] for s in ids])
cands = {n: Xtr[:, j] for j, n in enumerate(NAMES)}
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
cands["logreg6"] = cross_val_predict(lr, Xtr, ys, cv=StratifiedKFold(5, shuffle=True, random_state=1),
                                     method="predict_proba")[:, 1]
cv = {n: roc_auc_score(ys, v) for n, v in cands.items()}
best = max(cv, key=cv.get)
print("CV AUC over 270 training slides (out-of-fold tile probabilities):")
for n, v in cv.items(): print(f"  {n:10s} {v:.3f}" + ("   <- selected on training CV" if n == best else ""))

full = train_tile(ids); lr.fit(Xtr, ys)  # one classifier on all training slides; test scored once
y = te.label.values
for tag, d, k in [("s512", "feats", 1), ("s256", "feats256", 4)]:
    X = np.array([sfeat(tile_probs(full, torch.load(f"{d}/{s}.pt")["f20"]), k) for s in te.slide_id])
    P = {n: X[:, j] for j, n in enumerate(NAMES)}; P["logreg6"] = lr.predict_proba(X)[:, 1]
    print(f"test AUC at {tag} (129 slides):")
    for n, v in P.items():
        print(f"  {n:10s} {roc_auc_score(y, v):.3f}" + ("   <- selected" if n == best else ""))
        nm = n.replace(">", "gt")
        pd.DataFrame({"slide_id": te.slide_id, "y": y, "p_mean": v}).to_csv(f"results_tile/preds_{nm}_{tag}.csv", index=False)

import argparse, json, os, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
p = argparse.ArgumentParser()
p.add_argument("--manifest", default="manifest.csv"); p.add_argument("--dense", default="feats256")
p.add_argument("--seeds", type=int, default=3); p.add_argument("--out", default="results_dense")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"

class MIL(nn.Module):
    def __init__(s, d_in, kind, d=512, h=256):
        super().__init__(); s.kind = kind
        s.fc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(0.25))
        s.V, s.U, s.w, s.cls = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1), nn.Linear(d, 1)
    def forward(s, x):
        h = s.fc(x)
        if s.kind == "attn":
            att = torch.softmax(s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1), 0)
            z = (att.unsqueeze(-1) * h).sum(0)
        else:
            z = h.max(0).values
        return s.cls(z).squeeze()

df = pd.read_csv(a.manifest)
tr = df[df.split == "train"]
te = df[(df.split == "test") & np.array([os.path.exists(f"{a.dense}/{s}.pt") for s in df.slide_id])]
print(len(te), "test slides with dense features", flush=True)
train = {s: torch.load(f"feats/{s}.pt")["f20"] for s in tr.slide_id}
ytr = dict(zip(tr.slide_id, tr.label)); ids = list(tr.slide_id)

def fit(kind, epochs, seed):                       # same recipe as cv_mil.py
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = MIL(2048, kind).to(dev); opt = torch.optim.Adam(m.parameters(), 2e-4, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        m.train()
        for i in rng.permutation(len(ids)):
            s = ids[i]
            loss = lossf(m(train[s].to(dev).float()), torch.tensor(float(ytr[s]), device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def predict(m, d):
    m.eval()
    return np.array([torch.sigmoid(m(torch.load(f"{d}/{s}.pt")["f20"].to(dev).float())).item() for s in te.slide_id])

y = te.label.values
tp = np.array([int(np.load(f"patches/{s}.npz")["labels"].sum()) for s in te.slide_id])
small = (y == 1) & (tp < 10); keep = ~small
for kind in ["attn", "max"]:
    ep = json.load(open(f"results_cv/{kind}_20x.json"))["epochs"]
    P = {"s512": [], "s256": []}
    for seed in range(a.seeds):
        m = fit(kind, ep, 100 + seed)
        P["s512"].append(predict(m, "feats")); P["s256"].append(predict(m, a.dense))
    for k, v in P.items():
        aucs = [roc_auc_score(y, q) for q in v]; ens = np.mean(v, 0)
        print(f"{kind} {k}: AUC {np.mean(aucs):.3f}+/-{np.std(aucs):.3f} | ensemble {roc_auc_score(y, ens):.3f} | "
              f"without small-lesion slides {roc_auc_score(y[keep], ens[keep]):.3f} | "
              f"mean prob on the {int(small.sum())} small-lesion tumor slides {ens[small].mean():.3f}", flush=True)
        pd.DataFrame({"slide_id": te.slide_id, "y": y, "p_mean": ens}).to_csv(f"{a.out}/preds_{kind}_{k}.csv", index=False)

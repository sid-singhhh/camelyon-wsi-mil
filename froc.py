import argparse, json, os, numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import ndimage
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--manifest", default="manifest.csv")
p.add_argument("--train_feats", default="feats")
p.add_argument("--feats", default="feats")
p.add_argument("--patches", default="patches")
p.add_argument("--tag", default="s512")
p.add_argument("--out", default="results_froc")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda"
df = pd.read_csv(a.manifest)
tr = df[df.split == "train"]
te = df[(df.split == "test") & np.array([os.path.exists(f"{a.feats}/{s}.pt") for s in df.slide_id])]
print(len(te), "test slides with features in", a.feats, flush=True)

clf = nn.Linear(2048, 1).to(dev)
if os.path.exists("tile_clf.pt"):
    ck = torch.load("tile_clf.pt"); mu, sd = ck["mu"], ck["sd"]; clf.load_state_dict(ck["w"])
else:
    X, Y = [], []
    for s in tr.slide_id:
        d = torch.load(f"{a.train_feats}/{s}.pt"); X.append(d["f20"]); Y.append(d["labels"])
    X, Y = torch.cat(X), torch.cat(Y).float()
    mu = X.float().mean(0); sd = X.float().std(0) + 1e-6
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=((Y == 0).sum() / (Y == 1).sum()).to(dev))
    torch.manual_seed(0)
    for ep in range(10):
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad()
            lossf(clf(((X[idx].float() - mu) / sd).to(dev)).squeeze(1), Y[idx].to(dev)).backward(); opt.step()
    torch.save({"mu": mu, "sd": sd, "w": clf.state_dict()}, "tile_clf.pt")
    del X

@torch.no_grad()
def probs(f):
    return torch.cat([torch.sigmoid(clf(((f[i:i + 16384].float() - mu) / sd).to(dev)).squeeze(1)).cpu()
                      for i in range(0, len(f), 16384)]).numpy()

R, RTOL, FLOOR = 2048.0, 8, 0.01
ITC_UM, UM_PER_PX = 200.0, 0.24      # components under 200 um across are ignored
dets, n_les, n_small, ty, tp_ = [], 0, 0, [], []
for r in te.itertuples():
    d = torch.load(f"{a.feats}/{r.slide_id}.pt"); m = np.load(f"{a.patches}/{r.slide_id}.npz")
    pr = probs(d["f20"]); ty.append(m["labels"]); tp_.append(pr)
    c = m["coords"].astype(np.float64); mds = float(m["mds"]); size0 = float(m["size0"])
    min_area = np.pi * (ITC_UM / UM_PER_PX / mds / 2) ** 2        # about 500 mask pixels
    lab = np.zeros(m["tumor"].shape, np.int32)
    if m["tumor"].any():
        cc, n = ndimage.label(m["tumor"] > 0)
        areas = np.bincount(cc.ravel(), minlength=n + 1); lut = np.zeros(n + 1, np.int32)
        for k in range(1, n + 1):
            if areas[k] >= min_area: n_les += 1; lut[k] = n_les
            else: n_small += 1; lut[k] = -1                       # ignored small component
        lab = lut[cc]
    cx, cy = (c[:, 0] + size0 / 2) / mds, (c[:, 1] + size0 / 2) / mds
    sup = np.zeros(len(pr), bool)
    for i in np.argsort(-pr):
        if pr[i] < FLOOR: break
        if sup[i]: continue
        x, y = int(cx[i]), int(cy[i])
        w = lab[max(0, y - RTOL): y + RTOL + 1, max(0, x - RTOL): x + RTOL + 1]
        big = w[w > 0]
        if big.size: dets.append((float(pr[i]), int(np.bincount(big).argmax())))
        elif not (w < 0).any(): dets.append((float(pr[i]), 0))   # false positive
        sup |= ((c[:, 0] - c[i, 0]) ** 2 + (c[:, 1] - c[i, 1]) ** 2) <= R * R

dets.sort(key=lambda t: -t[0])
fp, seen, fps, sens = 0, set(), [], []
for sc, lid in dets:
    if lid == 0: fp += 1
    else: seen.add(lid)
    fps.append(fp / len(te)); sens.append(len(seen) / n_les)
fps, sens = np.array(fps), np.array(sens)
rates = [0.25, 0.5, 1, 2, 4, 8]
at = [float(sens[fps <= q].max()) if (fps <= q).any() else 0.0 for q in rates]
ty, tp_ = np.concatenate(ty), np.concatenate(tp_)
res = dict(tag=a.tag, slides=len(te), lesions=n_les, ignored_small=n_small, detections=len(dets), tiles=int(len(ty)),
           tumor_tiles=int(ty.sum()), tile_auc=float(roc_auc_score(ty, tp_)),
           sens_at=dict(zip(map(str, rates), at)), froc=float(np.mean(at)), fps=fps.tolist(), sens=sens.tolist())
json.dump(res, open(f"{a.out}/froc_{a.tag}.json", "w"))
print(f"[{a.tag}] slides {len(te)} | lesions {n_les} (ignored small: {n_small}) | tiles {len(ty)} ({int(ty.sum())} tumor) | tile AUC {res['tile_auc']:.3f}")
print("sensitivity at 1/4,1/2,1,2,4,8 FP/slide:", [round(x, 3) for x in at], "| FROC score", round(res["froc"], 3))

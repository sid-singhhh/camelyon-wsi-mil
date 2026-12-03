import argparse, os, numpy as np, pandas as pd, torch, torch.nn as nn, torchvision, openslide
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
PATCH = 256

class Bag(Dataset):
    def __init__(self, path, coords):
        self.path, self.coords, self.slide = path, coords, None
        s = openslide.OpenSlide(path)
        self.lv = s.get_best_level_for_downsample(2); self.ds = s.level_downsamples[self.lv]
        self.tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def __len__(self): return len(self.coords)
    def __getitem__(self, i):
        if self.slide is None: self.slide = openslide.OpenSlide(self.path)
        x, y = self.coords[i]
        half = PATCH * self.ds / 2
        cx, cy = x + half, y + half
        img = self.slide.read_region((int(cx - half), int(cy - half)), self.lv, (PATCH, PATCH)).convert("RGB")
        return self.tf(img)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="manifest.csv"); p.add_argument("--patches", default="patches256")
    p.add_argument("--out", default="feats256"); p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2"); model.fc = nn.Identity()
    model = model.cuda().eval()
    for r in pd.read_csv(a.manifest).itertuples():
        out, pf = f"{a.out}/{r.slide_id}.pt", f"{a.patches}/{r.slide_id}.npz"
        if os.path.exists(out) or not os.path.exists(pf): continue
        meta = np.load(pf)
        if len(meta["coords"]) == 0: continue
        dl = DataLoader(Bag(r.path, meta["coords"]), batch_size=a.bs, num_workers=a.workers)
        f = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in tqdm(dl, leave=False): f.append(model(b.cuda(non_blocking=True)).half().cpu())
        torch.save({"f20": torch.cat(f), "labels": torch.tensor(meta["labels"])}, out)

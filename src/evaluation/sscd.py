"""SSCD copy-detection scores (Pizzi et al., CVPR 2022): each image's highest cosine similarity to a training image.

Model: the public sscd_disc_mixup TorchScript ResNet-50 (downloaded once to ~/.cache/torch/sscd/). Images are resized
to 288 px on the short side (32 px CIFAR-10 images are upscaled bicubically), ImageNet-normalized, and the 512-d
descriptors L2-normalized. A real row of held-out images is scored the same way, so the scale is calibrated per
dataset; a sample counts as a copy above the 0.99 quantile of the real row.

The dataset scripts (experiments/*/fidelity/sscd_scores.py) supply the training and real images and call main().
"""
import argparse
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
MODEL_PATH = Path.home() / ".cache/torch/sscd/sscd_disc_mixup.torchscript.pt"
SEED0 = 10_000
TRANSFORM = transforms.Compose([
    transforms.Resize(288, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class Images(Dataset):
    """Items are PIL-loadable paths, (path, flip) pairs, or uint8 HWC arrays."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        if isinstance(item, np.ndarray):
            image = Image.fromarray(item)
        else:
            path, flip = item if isinstance(item, tuple) else (item, False)
            image = Image.open(path).convert("RGB")
            if flip:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
        return TRANSFORM(image)


def load_model(device):
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODEL_URL}", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return torch.jit.load(str(MODEL_PATH), map_location="cpu").to(device).eval()


@torch.no_grad()
def descriptors(model, items, device, batch):
    out = []
    for x in DataLoader(Images(items), batch_size=batch, num_workers=0):
        out.append(torch.nn.functional.normalize(model(x.to(device)).float(), dim=1).cpu())
    return torch.cat(out).half()


def cached(store, path, name, model, items, device, batch):
    if name not in store:
        store[name] = descriptors(model, items, device, batch)
        torch.save(store, path)
        print(f"  descriptors: {name} {tuple(store[name].shape)}", flush=True)
    return store[name]


def to_uint8(x):
    """[N, 3, H, W] in [-1, 1] -> list-able uint8 [N, H, W, 3]."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def score(query, train, chunk=4096):
    """Highest cosine similarity of each query descriptor to the training descriptors, and its index."""
    sims, idx = [], []
    t = train.float()
    for q in query.float().split(chunk):
        best = (q @ t.T).max(1)
        sims.append(best.values)
        idx.append(best.indices)
    return torch.cat(sims).numpy(), torch.cat(idx).numpy()


def main(exp, references, description):
    """Score the real row and every complete run in exp/samples/; write exp/results/sscd_n{n}.csv.

    references(n_real) -> (training items, real held-out items). Descriptors are cached in
    exp/cache/sscd_descriptors.pt. CSV columns: run, seed (or real-image index), sim, nn_idx."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--n", type=int, default=2000, help="seeds per run (and real images)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default=os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/ next to this script")
    args = p.parse_args()
    model = load_model(args.device)
    seeds = list(range(SEED0, SEED0 + args.n))
    store_path = exp / "cache/sscd_descriptors.pt"
    store = torch.load(store_path) if store_path.exists() else {}
    train_items, real_items = references(args.n)
    train = cached(store, store_path, f"train_{len(train_items)}", model, train_items, args.device, args.batch)
    sim, nn = score(cached(store, store_path, f"real_{args.n}", model, real_items, args.device, args.batch), train)
    rows = [pd.DataFrame({"run": "real", "seed": range(len(sim)), "sim": sim, "nn_idx": nn})]
    for run in sorted(d.name for d in (exp / "samples").iterdir() if d.is_dir()):
        paths = [exp / "samples" / run / f"{s:06d}.png" for s in seeds]
        if not all(q.exists() for q in paths):
            print(f"  {run}: skipped, incomplete", flush=True)
            continue
        q = cached(store, store_path, f"{run}_seeds{seeds[0]}-{seeds[-1]}", model, paths, args.device, args.batch)
        sim, nn = score(q, train)
        rows.append(pd.DataFrame({"run": run, "seed": seeds, "sim": sim, "nn_idx": nn}))
    df = pd.concat(rows, ignore_index=True)
    out_dir = args.out_dir or exp / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"sscd_n{args.n}.csv"
    df.to_csv(out, index=False)
    threshold = df[df.run.eq("real")].sim.quantile(0.99)
    summary = df.groupby("run", sort=False).sim.agg(median="median", copies_pct=lambda s: 100 * (s > threshold).mean())
    print(f"copy threshold (0.99 quantile of real): {threshold:.3f}")
    print(summary.round(3).to_string())
    print(f"-> {out}", flush=True)

"""SSCD copy-detection scores (Pizzi et al., CVPR 2022) of every generated run against its training set.

For each image: the highest cosine similarity of its SSCD descriptor to any training image (CIFAR-10: the 50k training
images; CelebA-HQ: the 200 fine-tuning images, flipped where the fine-tuning latent is a mirror image). A real row of
held-out images (2000 CIFAR-10 test images; 2000 CelebA-HQ faces outside the fine-tuning set) is scored the same way,
so the scale is calibrated per dataset. Somepalli et al. (CVPR 2023) read similarity > 0.5 as a replica.

    .venv/bin/python experiments/fidelity_summary/sscd.py --n 2000
    .venv/bin/python experiments/fidelity_summary/sscd.py --n 20 --datasets celeba      # smoke test

Model: the public sscd_disc_mixup TorchScript ResNet-50 (downloaded once to ~/.cache/torch/sscd/). Images are resized
to 288 px on the short side (CIFAR-10's 32 px images are upscaled bicubically), ImageNet-normalized, and the 512-d
descriptors L2-normalized. Descriptors are cached per dataset in fidelity/cache/sscd_descriptors.pt; per-image scores go
to fidelity/results/sscd_n{n}.csv (columns: run, seed or index, sim, nn_idx).
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.cifar10 import load_cifar10  # noqa: E402

MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
MODEL_PATH = Path.home() / ".cache/torch/sscd/sscd_disc_mixup.torchscript.pt"
SEED0 = 10_000
EXP = {"cifar": ROOT / "experiments/cifar10_openai/fidelity", "celeba": ROOT / "experiments/celeba_hq/fidelity"}
CELEBA_IMAGES = ROOT / "data/celeba_hq/images"
CELEBA_FINETUNE_IDX = ROOT / "experiments/celeba_hq/checkpoints/celeba_hq_finetune_train_idx.npy"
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
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def references(dataset, n_real):
    """(training items, real held-out items) for a dataset."""
    if dataset == "cifar":
        train, _ = load_cifar10(split="train")
        test, _ = load_cifar10(split="test")
        idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:n_real]   # real row: test-set randperm, seed 0
        return list(to_uint8(train)), list(to_uint8(test[idx]))
    files = sorted(os.listdir(CELEBA_IMAGES))
    finetune = np.load(CELEBA_FINETUNE_IDX)
    train = [(CELEBA_IMAGES / files[i % len(files)], bool(i >= len(files))) for i in finetune]
    used = {int(i) % len(files) for i in finetune}
    held_out = [i for i in range(len(files)) if i not in used]
    real = np.random.RandomState(0).choice(held_out, n_real, replace=False)
    return train, [CELEBA_IMAGES / files[i] for i in real]


def score(query, train, chunk=4096):
    """Highest cosine similarity of each query descriptor to the training descriptors, and its index."""
    sims, idx = [], []
    t = train.float()
    for q in query.float().split(chunk):
        best = (q @ t.T).max(1)
        sims.append(best.values)
        idx.append(best.indices)
    return torch.cat(sims).numpy(), torch.cat(idx).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=2000, help="seeds per run (and real images)")
    p.add_argument("--datasets", nargs="+", default=["cifar", "celeba"], choices=["cifar", "celeba"])
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default=os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = p.parse_args()
    model = load_model(args.device)
    seeds = list(range(SEED0, SEED0 + args.n))

    for dataset in args.datasets:
        exp = EXP[dataset]
        print(f"{dataset}: device={args.device}", flush=True)
        store_path = exp / "cache/sscd_descriptors.pt"
        store = torch.load(store_path) if store_path.exists() else {}
        train_items, real_items = references(dataset, args.n)
        train = cached(store, store_path, f"train_{len(train_items)}", model, train_items, args.device, args.batch)
        rows = []
        sim, nn = score(cached(store, store_path, f"real_{args.n}", model, real_items, args.device, args.batch), train)
        rows.append(pd.DataFrame({"run": "real", "seed": range(len(sim)), "sim": sim, "nn_idx": nn}))
        for run in sorted(d.name for d in (exp / "samples").iterdir() if d.is_dir()):
            paths = [exp / "samples" / run / f"{s:06d}.png" for s in seeds]
            if not all(q.exists() for q in paths):
                print(f"  {run}: skipped, incomplete", flush=True)
                continue
            q = cached(store, store_path, f"{run}_seeds{seeds[0]}-{seeds[-1]}", model, paths, args.device, args.batch)
            sim, nn = score(q, train)
            rows.append(pd.DataFrame({"run": run, "seed": seeds, "sim": sim, "nn_idx": nn}))
        df = pd.concat(rows, ignore_index=True)
        out = exp / f"results/sscd_n{args.n}.csv"
        df.to_csv(out, index=False)
        summary = df.groupby("run", sort=False).sim.agg(
            median="median", q90=lambda s: s.quantile(0.9), above_05=lambda s: 100 * (s > 0.5).mean())
        print(summary.round(3).to_string())
        print(f"-> {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()

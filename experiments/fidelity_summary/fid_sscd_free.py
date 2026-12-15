"""FID and Vendi on SSCD-free samples, with Inception-v3 or DINOv2 features, for CelebA-HQ and CIFAR-10.

FID rewards memorized samples, since copies of training images are realistic. So every generated sample whose SSCD
score (highest cosine similarity of its copy-detection descriptor to any training image, from sscd.py) is above the
0.99 quantile of the real held-out images' scores is dropped first; the same threshold as the SSCD rate in
sscd.py (CelebA-HQ 0.491, CIFAR-10 0.895). The real row is not cut.

FID: each run's FID on n = 500 samples drawn without replacement from its SSCD-free samples, over 20 draws (draw d uses
torch seed d); fid_mean / fid_std are the mean and standard deviation over the draws. The same n for every run keeps
FID's small-sample bias the same (unguided keeps only 678 SSCD-free samples on CelebA-HQ). fid_std understates for runs
with few SSCD-free samples, since their draws overlap more.

Vendi score (Friedman & Dieng, 2023), cosine kernel: exp(entropy of the eigenvalues of K/n), the effective number of
distinct samples. On all 2000 samples per run, and on the same SSCD-free draws as the FID (mean and std).

Reference (FID) and real row:
- CelebA-HQ: the ~27.8k CelebA-HQ faces outside the 200 fine-tuning images and the real row; real row = 2000 held-out
  faces (as in sscd.py).
- CIFAR-10: the 8000 test images outside the real row; real row = 2000 test images (test-set randperm, seed 0,
  as in sscd.py).

Features:
- inception: Inception-v3 pool, 2048-d (torch-fidelity "inception-v3-compat"), as in the retired
  rebuttal metrics scripts. Read from cache/inception_features.pt (never written); missing sets go to cache/inception_features_renorm.pt.
- dinov2: DINOv2 ViT-L/14 CLS embedding, 1024-d (FD_DINOv2, Stein et al., 2023); bicubic resize to 224, ImageNet
  normalization; MPS if available. Cached in cache/dinov2_features.pt; outputs tagged _dinov2.

    # 1) features (only the sets not cached yet; per dataset and feature model)
    .venv/bin/python experiments/fidelity_summary/fid_sscd_free.py features --dataset celeba --model inception
    # 2) FID and Vendi -> {dataset}/fidelity/results/fid{_dinov2}_sscdfree_n500.csv, vendi{_dinov2}_n2000.csv
    .venv/bin/python experiments/fidelity_summary/fid_sscd_free.py score --dataset celeba --model inception

`score` refuses to overwrite an existing CSV; --out-dir writes elsewhere (e.g. to check that a rerun reproduces).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.cifar10 import load_cifar10  # noqa: E402

SEED0, N = 10_000, 2000            # seeds 10000-11999
N_DRAW, DRAWS = 500, 20
SSCD_QUANTILE = 0.99
KEY = f"_seeds{SEED0}-{SEED0 + N - 1}"
RUNS = ["unguided", "fr_renorm_q0.99", "fr_dirknn1_renorm_q0.99", "amg", "bm"]
DATASETS = {   # fidelity/ folder, SPELL runs, and the cache keys of the real row and of the reference
    "celeba": {"dir": ROOT / "experiments/celeba_hq/fidelity", "spell": ["spell_r29", "spell_r66"],
               "real": "real_heldout2000_seed0", "reference": "full_reference_minus_finetune_and_real2000"},
    "cifar": {"dir": ROOT / "experiments/cifar10_openai/fidelity", "spell": ["spell_r18", "spell_r36"],
              "real": "floor_test2000_seed0", "reference": "test_heldout8000_seed0"},
}
DINO_MODEL, DINO_REVISION = "facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"


class PngImages(Dataset):
    """Image files -> uint8 [3, H, W], resized to `size` x `size` (LANCZOS) if given."""

    def __init__(self, paths, size=None):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        if self.size is not None and image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


class TensorImages(Dataset):
    """[N, 3, 32, 32] in [-1, 1] -> uint8 [3, 32, 32], as torch-fidelity expects."""

    def __init__(self, x):
        self.x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def stats(f):
    f = f.double().numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def fid_fast(f, ref_stats, ref_sqrt):
    """FID via tr sqrtm(S S_r) = sum of sqrt eigenvalues of S_r^1/2 S S_r^1/2 (symmetric, so eigvalsh is fast)."""
    (mu, sigma), (mu_r, sigma_r) = stats(f), ref_stats
    ev = np.clip(np.linalg.eigvalsh(ref_sqrt @ sigma @ ref_sqrt), 0, None)
    return float(((mu - mu_r) ** 2).sum() + np.trace(sigma) + np.trace(sigma_r) - 2 * np.sqrt(ev).sum())


def runs(dataset):
    return RUNS + DATASETS[dataset]["spell"]


def image_sets(dataset):
    """{cache key: Dataset of uint8 [3, H, W] images} for the real row, the reference and every run."""
    cfg = DATASETS[dataset]
    pngs = {r: [cfg["dir"] / f"samples/{r}/{s:06d}.png" for s in range(SEED0, SEED0 + N)] for r in runs(dataset)}
    if dataset == "celeba":
        images = ROOT / "data/celeba_hq/images"
        files = sorted(os.listdir(images))
        finetune = np.load(ROOT / "experiments/celeba_hq/checkpoints/celeba_hq_finetune_train_idx.npy")
        used = {int(i) % len(files) for i in finetune}
        held_out = [i for i in range(len(files)) if i not in used]
        real = np.random.RandomState(0).choice(held_out, N, replace=False)
        reference = sorted(set(held_out) - {int(i) for i in real})
        out = {cfg["real"]: PngImages([images / files[i] for i in real], 256),
               cfg["reference"]: PngImages([images / files[i] for i in reference], 256)}
        out.update({r + KEY: PngImages(p, 256) for r, p in pngs.items()})
    else:
        test, _ = load_cifar10(split="test")
        perm = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))
        out = {cfg["real"]: TensorImages(test[perm[:N]]), cfg["reference"]: TensorImages(test[perm[N:]])}
        out.update({r + KEY: PngImages(p) for r, p in pngs.items()})
    for r, p in pngs.items():
        assert all(q.exists() for q in p), f"{dataset} {r}: PNGs missing"
    return out


def stores(dataset, model):
    """(read-only cache or None, writable cache) for this dataset and feature model."""
    cache = DATASETS[dataset]["dir"] / "cache"
    if model == "inception":
        return cache / "inception_features.pt", cache / "inception_features_renorm.pt"
    return None, cache / "dinov2_features.pt"


def inception_extractor():
    from torch_fidelity.utils import create_feature_extractor, get_featuresdict_from_dataset
    fe = create_feature_extractor("inception-v3-compat", ["2048"], cuda=False, verbose=False)
    return lambda ds: get_featuresdict_from_dataset(ds, fe, 64, False, False, False)["2048"].double()


def dinov2_extractor(batch=64):
    from transformers import Dinov2Model
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Dinov2Model.from_pretrained(DINO_MODEL, revision=DINO_REVISION).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(ds):
        feats, t0 = [], time.time()
        for b, x in enumerate(torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=0)):
            x = torch.nn.functional.interpolate(x.to(device).float() / 255, size=(224, 224), mode="bicubic",
                                                antialias=True, align_corners=False).clamp(0, 1)
            feats.append(model(pixel_values=(x - mean) / std).pooler_output.cpu().double())
            if (b + 1) % 100 == 0:
                print(f"    {(b + 1) * batch}/{len(ds)} ({(b + 1) * batch / (time.time() - t0):.0f} img/s)", flush=True)
        return torch.cat(feats)
    return extract


def compute_features(dataset, model):
    """Features of every set not cached yet; saved after each set, so an interrupted run resumes."""
    read_only, path = stores(dataset, model)
    have = set(torch.load(read_only)) if read_only else set()
    store = torch.load(path) if path.exists() else {}
    todo = {k: ds for k, ds in image_sets(dataset).items() if k not in have and k not in store}
    extract = (inception_extractor if model == "inception" else dinov2_extractor)() if todo else None
    for name, ds in todo.items():
        print(f"  features: {name} ({len(ds)} images)", flush=True)
        store[name] = extract(ds)
        torch.save(store, path)
    print(f"{dataset}/{model}: {len(todo)} sets computed -> {path.relative_to(ROOT)}", flush=True)


def load_sets(dataset, model):
    """Reference features and {row: (features [2000, d], indices of its SSCD-free samples)}."""
    cfg = DATASETS[dataset]
    read_only, path = stores(dataset, model)
    store = {**(torch.load(read_only) if read_only else {}), **torch.load(path)}
    sscd = pd.read_csv(cfg["dir"] / "results/sscd_n2000.csv")
    threshold = sscd[sscd.run.eq("real")].sim.quantile(SSCD_QUANTILE)
    print(f"{dataset}/{model}: SSCD threshold {threshold:.3f}", flush=True)
    sets = {"real": (store[cfg["real"]], np.arange(N))}
    for run in runs(dataset):
        s = sscd[sscd.run.eq(run)].set_index("seed").sim.reindex(range(SEED0, SEED0 + N))
        assert s.notna().all(), f"{run}: SSCD scores missing"
        sets[run] = (store[run + KEY], np.flatnonzero(s.values <= threshold))
    return store[cfg["reference"]], sets


def draw(kept, n, d):
    """Draw d: n of the SSCD-free indices, without replacement, torch seed d."""
    assert len(kept) >= n, f"only {len(kept)} SSCD-free samples"
    return torch.from_numpy(kept)[torch.randperm(len(kept), generator=torch.Generator().manual_seed(d))[:n]]


def vendi(x):
    x = torch.nn.functional.normalize(x.double(), dim=1)
    ev = torch.linalg.eigvalsh(x @ x.T / len(x)).clamp(min=0)
    ev = ev[ev > 0]
    return float(torch.exp(-(ev * ev.log()).sum()))


def score(dataset, model, out_dir):
    tag = "_dinov2" if model == "dinov2" else ""
    fid_out, vendi_out = out_dir / f"fid{tag}_sscdfree_n{N_DRAW}.csv", out_dir / f"vendi{tag}_n{N}.csv"
    for out in (fid_out, vendi_out):
        assert not out.exists(), f"{out} exists; not overwriting"
    ref, sets = load_sets(dataset, model)
    ref_stats = stats(ref)
    w, v = np.linalg.eigh(ref_stats[1])
    ref_sqrt = (v * np.sqrt(np.clip(w, 0, None))) @ v.T

    fid_rows, vendi_rows = [], []
    for run, (f, kept) in sets.items():
        xs = [f[draw(kept, N_DRAW, d)] for d in range(DRAWS)]
        fids = np.array([fid_fast(x, ref_stats, ref_sqrt) for x in xs])
        means = np.array([float(((x.double().mean(0).numpy() - ref_stats[0]) ** 2).sum()) for x in xs])
        vs = np.array([vendi(x) for x in xs])
        fid_rows.append({"run": run, "n_kept": len(kept), "n": N_DRAW, "draws": DRAWS, "fid_mean": fids.mean(),
                         "fid_std": fids.std(ddof=1), "fid_mean_term": means.mean(), "fid_cov_term": (fids - means).mean()})
        vendi_rows.append({"run": run, "n": len(f), "vendi": vendi(f), "n_kept": len(kept),
                           f"vendi_sscdfree_n{N_DRAW}_mean": vs.mean(), f"vendi_sscdfree_n{N_DRAW}_std": vs.std(ddof=1)})
        print(f"  {run}: kept {len(kept)}, FID {fids.mean():.2f} ± {fids.std(ddof=1):.2f}, "
              f"Vendi {vendi_rows[-1]['vendi']:.2f} (all), {vs.mean():.2f} ± {vs.std(ddof=1):.2f} (SSCD-free)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fid_rows).to_csv(fid_out, index=False)
    pd.DataFrame(vendi_rows).to_csv(vendi_out, index=False)
    print(f"-> {fid_out}\n-> {vendi_out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["features", "score"])
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--model", default="inception", choices=["inception", "dinov2"])
    p.add_argument("--out-dir", type=Path, default=None, help="default: {dataset}/fidelity/results")
    args = p.parse_args()
    if args.step == "features":
        compute_features(args.dataset, args.model)
    else:
        score(args.dataset, args.model, args.out_dir or DATASETS[args.dataset]["dir"] / "results")


if __name__ == "__main__":
    main()

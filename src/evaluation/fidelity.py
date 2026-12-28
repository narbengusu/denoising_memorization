"""FID and Vendi on SSCD-free samples, with Inception-v3 or DINOv2 features.

FID rewards copies, since copies of training images look real. So every sample whose SSCD score is above the 0.99
quantile of the real row's scores (results/sscd_n{n}.csv, from sscd_scores.py; real row = N_REAL = 2000 held-out
images) is dropped first; the real row itself is not cut.

Seeds 10000 to 10000 + n - 1 (--n, default 10000); 2000-seed results of the first round used n = 2000, n_draw = 500.
- FID: n_draw (--n-draw, default 2000) samples drawn without replacement from a run's SSCD-free samples, 20 draws
  (draw d uses torch seed d); mean and std over draws. The same n_draw for every run keeps FID's small-sample bias
  equal. A run with fewer than n_draw SSCD-free samples gets NaN. Also FID on all n samples, copies included (fid_all).
- Vendi (Friedman & Dieng, 2023), cosine kernel: exp(entropy of the eigenvalues of K/n), the effective number of
  distinct samples; on all n samples and on the same SSCD-free draws. Computed from the d x d feature Gram matrix
  when n > d (same nonzero eigenvalues), so n = 10000 needs no n x n kernel.
- Features: inception = Inception-v3 pool, 2048-d (torch-fidelity "inception-v3-compat"), cached in
  cache/inception_features.pt. dinov2 = DINOv2 ViT-L/14 CLS embedding, 1024-d (FD_DINOv2, Stein et al., 2023),
  bicubic resize to 224, ImageNet normalization; cached in cache/dinov2_features.pt, outputs tagged _dinov2.

The dataset scripts (experiments/*/fidelity/fid_vendi.py) supply the image sets and call main().
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

SEED0, N, N_REAL = 10_000, 10_000, 2000   # seeds 10000-19999; real row: 2000 held-out images (sscd.N_REAL)
N_DRAW, DRAWS = 2000, 20
SSCD_QUANTILE = 0.99


def key(n=N):
    """Feature-cache key suffix of a run's first n seeds."""
    return f"_seeds{SEED0}-{SEED0 + n - 1}"


KEY = key()
# Reported runs. CIFAR-10 FR uses the window CIFAR_LATE_LO-1 with eta 0.1 (0.35 = CelebA's guided fraction of steps).
CIFAR_LATE_LO = 0.35
CIFAR_LATE_RUNS = [f"fr_lo{CIFAR_LATE_LO:g}_hi1_eta0.1_q0.99", f"fr_lo{CIFAR_LATE_LO:g}_hi1_eta0.1_dirknn1_q0.99"]
CIFAR_RUNS = ["unguided", *CIFAR_LATE_RUNS, "amg", "bm", "geosteer"]
CELEBA_RUNS = ["unguided", "fr_q0.99", "fr_dirknn1_q0.99", "amg", "bm", "geosteer"]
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
    """[N, 3, H, W] in [-1, 1] -> uint8 [3, H, W], as torch-fidelity expects."""

    def __init__(self, x):
        self.x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def run_pngs(exp, runs, n=N):
    """{run: [exp/samples/{run}/{seed:06d}.png for the first n seeds]}, checked to exist."""
    pngs = {r: [exp / f"samples/{r}/{s:06d}.png" for s in range(SEED0, SEED0 + n)] for r in runs}
    for r, p in pngs.items():
        assert all(q.exists() for q in p), f"{r}: PNGs missing"
    return pngs


def stats(f):
    f = f.double().numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def fid_fast(f, ref_stats, ref_sqrt):
    """FID via tr sqrtm(S S_r) = sum of sqrt eigenvalues of S_r^1/2 S S_r^1/2 (symmetric, so eigvalsh is fast)."""
    (mu, sigma), (mu_r, sigma_r) = stats(f), ref_stats
    ev = np.clip(np.linalg.eigvalsh(ref_sqrt @ sigma @ ref_sqrt), 0, None)
    return float(((mu - mu_r) ** 2).sum() + np.trace(sigma) + np.trace(sigma_r) - 2 * np.sqrt(ev).sum())


def vendi(x):
    """Vendi score, cosine kernel. K/n = X X^T / n and X^T X / n share their nonzero eigenvalues, so the smaller one
    is used (d x d for n = 10000 samples of 1024- or 2048-d features)."""
    x = torch.nn.functional.normalize(x.double(), dim=1)
    gram = x @ x.T if len(x) <= x.shape[1] else x.T @ x
    ev = torch.linalg.eigvalsh(gram / len(x)).clamp(min=0)
    ev = ev[ev > 0]
    return float(torch.exp(-(ev * ev.log()).sum()))


def draw(kept, n, d):
    """Draw d: n of the SSCD-free indices, without replacement, torch seed d."""
    assert len(kept) >= n, f"only {len(kept)} SSCD-free samples"
    return torch.from_numpy(kept)[torch.randperm(len(kept), generator=torch.Generator().manual_seed(d))[:n]]


def inception_extractor():
    from torch_fidelity.utils import create_feature_extractor, get_featuresdict_from_dataset
    cuda = torch.cuda.is_available()
    fe = create_feature_extractor("inception-v3-compat", ["2048"], cuda=cuda, verbose=False)
    return lambda ds: get_featuresdict_from_dataset(ds, fe, 64, cuda, False, False)["2048"].double().cpu()


def dinov2_extractor(batch=64):
    from transformers import Dinov2Model
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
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


def stores(exp, model):
    """(read-only cache or None, writable cache) for a feature model."""
    if model == "inception":
        return None, exp / "cache/inception_features.pt"
    return None, exp / "cache/dinov2_features.pt"


def compute_features(exp, image_sets, model):
    """Features of every set not cached yet; saved after each set, so an interrupted run resumes."""
    read_only, path = stores(exp, model)
    have = set(torch.load(read_only)) if read_only and read_only.exists() else set()
    store = torch.load(path) if path.exists() else {}
    todo = {k: ds for k, ds in image_sets().items() if k not in have and k not in store}
    extract = (inception_extractor if model == "inception" else dinov2_extractor)() if todo else None
    for name, ds in todo.items():
        print(f"  features: {name} ({len(ds)} images)", flush=True)
        store[name] = extract(ds)
        torch.save(store, path)
    print(f"{model}: {len(todo)} sets computed -> {path}", flush=True)


def load_sets(exp, model, runs, real, reference, n=N):
    """Reference features and {row: (features [n, d], indices of its SSCD-free samples)}; the real row has N_REAL."""
    read_only, path = stores(exp, model)
    store = {**(torch.load(read_only) if read_only and read_only.exists() else {}), **torch.load(path)}
    sscd = pd.read_csv(exp / f"results/sscd_n{n}.csv")
    real_sim = sscd[sscd.run.eq("real")].sim
    threshold = real_sim.quantile(SSCD_QUANTILE)
    print(f"{model}: SSCD threshold {threshold:.3f} ({len(real_sim)} real images); reference {len(store[reference])} "
          "images", flush=True)
    assert len(store[real]) == len(real_sim), f"real row: {len(store[real])} features, {len(real_sim)} SSCD scores"
    sets = {"real": (store[real], np.arange(len(store[real])))}
    for run in runs:
        s = sscd[sscd.run.eq(run)].set_index("seed").sim.reindex(range(SEED0, SEED0 + n))
        assert s.notna().all(), f"{run}: SSCD scores missing"
        sets[run] = (store[run + key(n)], np.flatnonzero(s.values <= threshold))
    return store[reference], sets


def score(exp, model, runs, real, reference, out_dir, n=N, n_draw=N_DRAW):
    """fid{tag}_sscdfree_n{n_draw}_of{n}.csv: FID over the 20 draws of n_draw SSCD-free samples (fid_mean, fid_std),
    and FID on all n samples (fid_all, copies included). vendi{tag}_n{n}.csv: Vendi on all n samples, and mean / std
    over the same draws."""
    tag = "_dinov2" if model == "dinov2" else ""
    fid_out, vendi_out = out_dir / f"fid{tag}_sscdfree_n{n_draw}_of{n}.csv", out_dir / f"vendi{tag}_n{n}.csv"
    for out in (fid_out, vendi_out):
        assert not out.exists(), f"{out} exists; not overwriting"
    ref, sets = load_sets(exp, model, runs, real, reference, n)
    ref_stats = stats(ref)
    w, v = np.linalg.eigh(ref_stats[1])
    ref_sqrt = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    mean_term = lambda x: float(((x.double().mean(0).numpy() - ref_stats[0]) ** 2).sum())

    fid_rows, vendi_rows = [], []
    for run, (f, kept) in sets.items():
        if len(kept) >= n_draw:
            xs = [f[draw(kept, n_draw, d)] for d in range(DRAWS)]
            fids = np.array([fid_fast(x, ref_stats, ref_sqrt) for x in xs])
            means = np.array([mean_term(x) for x in xs])
            vs = np.array([vendi(x) for x in xs])
        else:
            print(f"  {run}: only {len(kept)} SSCD-free samples < {n_draw}; draws skipped (NaN)", flush=True)
            fids = means = vs = np.full(DRAWS, np.nan)
        fid_all = fid_fast(f, ref_stats, ref_sqrt)
        fid_rows.append({"run": run, "n_kept": len(kept), "n": n_draw, "draws": DRAWS, "fid_mean": fids.mean(),
                         "fid_std": fids.std(ddof=1), "fid_mean_term": means.mean(), "fid_cov_term": (fids - means).mean(),
                         "n_all": len(f), "fid_all": fid_all, "fid_all_mean_term": mean_term(f)})
        vendi_rows.append({"run": run, "n": len(f), "vendi": vendi(f), "n_kept": len(kept),
                           f"vendi_sscdfree_n{n_draw}_mean": vs.mean(), f"vendi_sscdfree_n{n_draw}_std": vs.std(ddof=1)})
        print(f"  {run}: kept {len(kept)}/{len(f)}, FID {fids.mean():.2f} ± {fids.std(ddof=1):.2f} (SSCD-free), "
              f"{fid_all:.2f} (all); Vendi {vendi_rows[-1]['vendi']:.2f} (all), {vs.mean():.2f} ± {vs.std(ddof=1):.2f} "
              "(SSCD-free)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fid_rows).to_csv(fid_out, index=False)
    pd.DataFrame(vendi_rows).to_csv(vendi_out, index=False)
    print(f"-> {fid_out}\n-> {vendi_out}", flush=True)


def main(exp, image_sets, runs, real, reference, description):
    """CLI: `features` computes uncached feature sets; `score` writes the FID and Vendi CSVs (never overwrites).

    image_sets(runs, n) -> {cache key: Dataset of uint8 [3, H, W]} for the real row (key `real`, N_REAL images), the
    FID reference (key `reference`) and every run in `runs` (key run + key(n)). --runs replaces the default run list
    (the CSV rows of each run depend only on that run, see score())."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("step", choices=["features", "score"])
    p.add_argument("--model", default="inception", choices=["inception", "dinov2"])
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/ next to this script")
    p.add_argument("--runs", nargs="+", default=runs, help=f"runs to process (default: {' '.join(runs)})")
    p.add_argument("--n", type=int, default=N, help=f"seeds per run (default {N}; reads results/sscd_n{{n}}.csv)")
    p.add_argument("--n-draw", type=int, default=N_DRAW, help=f"SSCD-free samples per FID / Vendi draw (default {N_DRAW})")
    args = p.parse_args()
    if args.step == "features":
        compute_features(exp, lambda: image_sets(args.runs, args.n), args.model)
    else:
        score(exp, args.model, args.runs, real, reference, args.out_dir or exp / "results", args.n, args.n_draw)

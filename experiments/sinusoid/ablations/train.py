"""Train the sinusoid score nets of the ablation grid, one per (N, w, seed).

Each model: N atoms with u ~ U[-3.2, 3.2] on y = 0.6 sin(w u), drawn after torch.manual_seed(seed); the same seed then
initializes and trains the network, with the settings of 01_train_score.ipynb (N = 20, w = 2, seed 0 is that model).
Writes checkpoints/N{N}_w{w}/seed{seed}/score_normal_N{N}.pt; models that already exist are skipped.

    python train.py                                   # the whole grid, in parallel
    python train.py --N 20 --w 2 --seed 0             # one model
    python train.py --N 10 20 --w 4 --workers 4       # part of the grid
"""
import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parents[2] / "src"))
from models import sinusoid as S  # noqa: E402

N_VALUES = [10, 20, 50]
W_VALUES = [2, 4, 8]
SEEDS = list(range(10))
CONFIG = dict(regime="normal", u_range=3.2, d=2, beta_min=0.1, beta_max=20.0, T=1.0,
              hidden=128, depth=3, batch=256, lr=2e-4, iters=50_000, n_steps=200, device="cpu")


def checkpoint_dir(N, w, seed):
    return EXP / "checkpoints" / f"N{N}_w{w:g}" / f"seed{seed}"


def train(N, w, seed):
    out = checkpoint_dir(N, w, seed) / f"score_normal_N{N}.pt"
    if out.exists():
        return f"N={N} w={w:g} seed={seed}: exists"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    config = {**CONFIG, "N_data": N, "w": float(w), "seed": seed}

    u_target = (torch.rand(N) * 2 - 1) * config["u_range"]
    X_target = S.manifold(u_target, w)
    net = S.ScoreNet(config["d"], config["hidden"], config["depth"])
    alpha_bar = lambda t: torch.exp(-(config["beta_min"] * t + 0.5 * (config["beta_max"] - config["beta_min"]) * t ** 2))

    start = time.perf_counter()
    opt = torch.optim.Adam(net.parameters(), lr=config["lr"])
    losses = []
    for i in range(config["iters"]):
        x0 = X_target[torch.randint(0, N, (config["batch"],))]
        t = torch.rand(len(x0)).clamp(min=1e-3) * config["T"]
        a = alpha_bar(t)[:, None]
        eps = torch.randn_like(x0)
        loss = ((net(a.sqrt() * x0 + (1 - a).sqrt() * eps, t) - eps) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    net.eval()

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")   # a killed run leaves no half-written checkpoint
    torch.save(dict(net_state=net.state_dict(), X_target=X_target, u_target=u_target, config=config,
                    loss_every_100=torch.tensor(losses).view(-1, 100).mean(1)), tmp)
    tmp.rename(out)
    return f"N={N} w={w:g} seed={seed}: trained in {time.perf_counter() - start:.0f}s, final loss {sum(losses[-1000:]) / 1000:.4f}"


def _train(job):
    return train(*job)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, nargs="+", default=N_VALUES)
    p.add_argument("--w", type=float, nargs="+", default=W_VALUES)
    p.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    args = p.parse_args()
    jobs = list(itertools.product(args.N, args.w, args.seed))
    print(f"{len(jobs)} models, {args.workers} workers")
    with Pool(args.workers) as pool:
        for i, message in enumerate(pool.imap_unordered(_train, jobs), 1):
            print(f"[{i}/{len(jobs)}] {message}", flush=True)


if __name__ == "__main__":
    main()

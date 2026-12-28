"""Dirichlet alpha sweep on the N = 20 sinusoid manifold: memorization, fidelity, and diversity.

Evaluates Unguided, Bayesian FR across a log-spaced grid of Dirichlet concentrations alpha,
Deterministic FR (alpha = inf), and a Real-manifold reference row on paired sampling seeds.
Diversity is measured by exact 1D Wasserstein-1 distance to the true u ~ U(-u_range, u_range)
distribution along y = 0.6 sin(2u), together with Naeem et al. (2020) Density and Coverage (k = 3).
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models import sinusoid as S  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_ALPHAS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)


def project_u(run, x):
    """Project 2D samples onto their nearest u coordinate on the sinusoid curve."""
    u_range = float(run["cfg"]["u_range"])
    curve = run["geometry"]["curve"]
    u_grid = torch.linspace(-u_range - 0.5, u_range + 0.5, len(curve))
    foot = torch.cdist(x.cpu(), curve).argmin(1)
    return u_grid[foot].numpy()


def w1_to_uniform(u, a, b):
    """Exact 1D Wasserstein-1 distance between empirical sample u and Uniform(a, b)."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    n = len(u_sorted)
    edges = np.linspace(a, b, n + 1)
    v0, v1 = edges[:-1], edges[1:]
    mid = 0.5 * (v0 + v1)

    left = u_sorted <= v0
    right = u_sorted >= v1
    inside = ~(left | right)

    contrib = np.empty(n, dtype=np.float64)
    contrib[left] = (mid[left] - u_sorted[left]) / n
    contrib[right] = (u_sorted[right] - mid[right]) / n
    contrib[inside] = (
        0.5 * ((u_sorted[inside] - v0[inside]) ** 2 + (v1[inside] - u_sorted[inside]) ** 2) / (b - a)
    )
    return float(contrib.sum())


def density_coverage(real, fake, k=3):
    """Naeem et al. (2020) Density and Coverage between equal-size real and fake 2D samples."""
    d_rr = torch.cdist(real, real)
    d_rr.fill_diagonal_(float("inf"))
    radii = d_rr.kthvalue(k, dim=1).values  # [n_real]

    d_rf = torch.cdist(real, fake)  # [n_real, n_fake]
    within = d_rf < radii[:, None]
    density = within.float().sum(dim=0).mean().item() / k
    coverage = within.any(dim=1).float().mean().item()
    return density, coverage


def sample_real(run, seed, n):
    """Draw n i.i.d. points from the true sinusoid distribution u ~ U(-u_range, u_range)."""
    u_range = float(run["cfg"]["u_range"])
    g = torch.Generator().manual_seed(int(seed))
    u = (2.0 * torch.rand(n, generator=g) - 1.0) * u_range
    return S.manifold(u, run["w"])


def evaluate_batch(run, x, real_ref, k_dc=3):
    """Memorization, fidelity MSE, exact 1D W1 to Uniform(-u_range, u_range), Density, Coverage."""
    u_range = float(run["cfg"]["u_range"])
    m = S.metrics(run, x)
    u = project_u(run, x)
    dens, cov = density_coverage(real_ref, x.cpu(), k=k_dc)
    return {
        "memorized_fraction": m["memorized_fraction"],
        "fidelity_mse": m["fidelity_mse"],
        "w1_u": w1_to_uniform(u, -u_range, u_range),
        "density": dens,
        "coverage": cov,
    }, u


def summarize(rows):
    keys = ["memorized_fraction", "fidelity_mse", "w1_u", "density", "coverage"]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


def make_plot(summary_rows, pooled_u, run, alphas, out_path):
    """Two-row figure: (top) metrics vs alpha; (bottom) 1D u-density showing midpoint spiking vs spread."""
    u_range = float(run["cfg"]["u_range"])
    atom_u = project_u(run, run["target"])
    by_label = {r["label"]: r for r in summary_rows}
    bayes_rows = [by_label[f"alpha={a:g}"] for a in alphas]
    xs = np.array(alphas, dtype=np.float64)

    fig = plt.figure(figsize=(13.5, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0])
    top = gs[0].subgridspec(1, 3, wspace=0.28)
    bot = gs[1].subgridspec(1, 4, wspace=0.22)

    specs = [
        ("memorized_fraction", "Memorized fraction (lower better)"),
        ("fidelity_mse", "Fidelity MSE (lower better)"),
        ("w1_u", r"1D $W_1$ to $\mathcal{U}(-3.2, 3.2)$ (lower better)"),
    ]
    for idx, (metric, title) in enumerate(specs):
        ax = fig.add_subplot(top[idx])
        means = np.array([r[f"{metric}_mean"] for r in bayes_rows])
        stds = np.array([r[f"{metric}_std"] for r in bayes_rows])
        ax.plot(xs, means, "o-", color="#1f77b4", lw=2, label="Bayesian FR")
        ax.fill_between(xs, means - stds, means + stds, color="#1f77b4", alpha=0.18)
        ax.axvline(1.0, color="0.5", ls=":", lw=1.2, label=r"$\alpha=1$ (Bayes bootstrap)")
        ax.axhline(by_label["Deterministic FR"][f"{metric}_mean"], color="#d62728", ls="--", lw=1.5,
                   label=r"Det. FR ($\alpha=\infty$)")
        ax.axhline(by_label["Unguided"][f"{metric}_mean"], color="0.35", ls="-.", lw=1.3, label="Unguided")
        if metric == "w1_u":
            ax.axhline(by_label["Real"][f"{metric}_mean"], color="#2ca02c", ls=":", lw=1.5, label="Real floor")
        ax.set_xscale("log")
        ax.set_xlabel(r"Dirichlet $\alpha$")
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8, frameon=False)

    panels = [
        ("Unguided", "Unguided"),
        (f"alpha={alphas[0]:g}", rf"Bayesian FR ($\alpha={alphas[0]:g}$)"),
        ("alpha=1", r"Bayesian FR ($\alpha=1$)"),
        ("Deterministic FR", r"Deterministic FR ($\alpha=\infty$)"),
    ]
    bins = np.linspace(-u_range, u_range, 41)
    uniform_pdf = 1.0 / (2.0 * u_range)
    for idx, (key, title) in enumerate(panels):
        ax = fig.add_subplot(bot[idx])
        if key in pooled_u:
            ax.hist(pooled_u[key], bins=bins, density=True, color="#1f77b4", alpha=0.65, edgecolor="white", lw=0.4)
        ax.axhline(uniform_pdf, color="#2ca02c", ls="--", lw=1.3, label="True uniform")
        ax.plot(atom_u, np.zeros_like(atom_u), "|", color="#d62728", ms=10, mew=1.3, label="Train atoms")
        ax.set_xlim(-u_range, u_range)
        ax.set_xlabel(r"Projected $u$")
        if idx == 0:
            ax.set_ylabel("Density")
            ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, alpha=0.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-data", type=int, default=20)
    p.add_argument("--eta", type=float, default=0.8)
    p.add_argument("--window", type=float, default=0.2, help="Guided final fraction of steps (default 0.2 -> [0.8, 1]).")
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--n-repeats", type=int, default=20)
    p.add_argument("--seed0", type=int, default=20260930)
    p.add_argument("--k-dc", type=int, default=3, help="k for Naeem et al. Density/Coverage.")
    p.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    p.add_argument("--out-csv", type=Path, default=OUT_DIR / "diversity_alpha_sweep.csv")
    p.add_argument("--out-fig", type=Path, default=OUT_DIR / "diversity_alpha_sweep.pdf")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    run = S.load(args.n_data)
    seeds = [args.seed0 + i for i in range(args.n_repeats)]
    base_settings = {**S.FR_SETTINGS, "window_lo": 1.0 - args.window, "window_hi": 1.0}

    methods = [
        ("Real", None, lambda s: sample_real(run, s + 9_000_000, args.n_samples)),
        ("Unguided", None, lambda s: S.unguided(run, s, args.n_samples)),
    ]
    for a in args.alphas:
        cfg = {**base_settings, "prior_alpha": float(a)}
        methods.append((f"alpha={a:g}", float(a), lambda s, c=cfg: S.fr(run, s, args.n_samples, args.eta, bayesian=True, settings=c)))
    methods.append(("Deterministic FR", float("inf"), lambda s: S.fr(run, s, args.n_samples, args.eta, bayesian=False, settings=base_settings)))

    # Shared real reference draws per repeat for Density/Coverage (independent of the Real row above).
    real_refs = {s: sample_real(run, s + 8_000_000, args.n_samples) for s in seeds}

    summary_rows = []
    pooled_u = {}
    header = f"{'Method':<18} {'Mem':>13} {'Fidelity MSE':>15} {'1D W1':>13} {'Density':>13} {'Coverage':>13}"
    print(f"Sinusoid N={args.n_data}, eta={args.eta}, window={args.window} "
          f"([{1.0 - args.window:g}, 1]), {args.n_repeats}x{args.n_samples} samples\n")
    print(header)
    print("-" * len(header))

    for label, alpha_val, sampler in methods:
        rep_metrics, u_list = [], []
        for s in seeds:
            x = sampler(s)
            m, u = evaluate_batch(run, x, real_refs[s], k_dc=args.k_dc)
            rep_metrics.append(m)
            u_list.append(u)
        pooled_u[label] = np.concatenate(u_list)
        stats = summarize(rep_metrics)
        row = {"label": label, "alpha": "" if alpha_val is None else alpha_val, **stats}
        summary_rows.append(row)
        print(
            f"{label:<18} "
            f"{stats['memorized_fraction_mean']:.3f}+/-{stats['memorized_fraction_std']:.3f}  "
            f"{stats['fidelity_mse_mean']:.5f}+/-{stats['fidelity_mse_std']:.5f}  "
            f"{stats['w1_u_mean']:.4f}+/-{stats['w1_u_std']:.4f}  "
            f"{stats['density_mean']:.3f}+/-{stats['density_std']:.3f}  "
            f"{stats['coverage_mean']:.3f}+/-{stats['coverage_std']:.3f}"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved CSV: {args.out_csv}")

    if not args.no_plot:
        make_plot(summary_rows, pooled_u, run, args.alphas, args.out_fig)
        print(f"Saved figure: {args.out_fig}")


if __name__ == "__main__":
    main()

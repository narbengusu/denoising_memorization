"""Run the sinusoid ablation (the sweeps of 02_ablation.ipynb) on every model trained by train.py.

Per model, every variant over the whole eta grid, on FR and on Bayesian FR, one sampling seed, N_SAMPLES samples:
  projection x evaluation  ambient / exact Eq. 8, at D_t(x_t) / at x_t
  k                        k_values(N): 2, 3, 5, 10, 20 up to N, and N
  q*                       Q_VALUES, including no floor
  window start             T_STARTS, end fixed at t = 0
  window end               T_ENDS, start fixed at t = 0.2
  controls                 FR energy; entropies of q of order 1, 2, inf; NN repulsion; random v1; random v2; SPELL
For SPELL the strength knob is the repellency radius, not eta, so it has its own grid (SPELL_RADII) and the
"eta" column of its rows holds that radius. The frontier comparison is unaffected: it reads (fidelity, memorized)
pairs over whatever grid each method was swept on.
Writes results/N{N}_w{w}/seed{seed}/runs.csv (one row per variant and eta) and samples.pt (final samples), then
results/all_runs.csv with every model's rows. Models whose runs.csv exists are skipped (delete it to rerun).

    python run_ablation.py                            # every model of the grid, in parallel
    python run_ablation.py --N 20 --w 2 --seed 0      # one model
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch

from train import EXP, N_VALUES, W_VALUES, SEEDS, checkpoint_dir

sys.path.insert(0, str(EXP.parents[2] / "src"))
from models import sinusoid as S, sinusoid_ablation as A  # noqa: E402

SAMPLING_SEED = 20260930   # initial and sampler noise; Dirichlet draws and random directions use fixed offsets of it
N_SAMPLES = 100
ETAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
Q_VALUES = [0.6, 0.75, 0.9, 0.95, 0.99, None]   # None: no temperature floor
# SPELL's radius, in the data's own units (atom spacing is ~0.07-0.19 here). Spans no-op to far off-manifold,
# covering FR's fidelity range at both ends so the frontiers are comparable.
SPELL_RADII = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4]
T_STARTS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0]  # guidance switches on at t = t_start (1.0: whole trajectory)
T_ENDS = [0.0, 0.02, 0.05, 0.1, 0.15]           # and off at t = t_end (0: up to the final step)
RESULTS = EXP / "results"
SAMPLERS = {"fr_variant": A.fr_variant, "nn_repulsion": A.nn_repulsion, "random_v1": A.random_v1,
            "spell": S.spell}


def k_values(N):
    return sorted({k for k in [2, 3, 5, 10, 20] if k <= N} | {N})


def configs(N):
    def fr_pair(sweep, variant, **change):
        return [dict(sweep=sweep, family=family, variant=variant, sampler="fr_variant",
                     kwargs={**A.BASELINE, **change, "bayesian": bayesian})
                for family, bayesian in [("FR", False), ("Bayesian FR", True)]]

    def control(variant, sampler, grid=None):
        return [dict(sweep="controls", family="control", variant=variant, sampler=sampler, kwargs={}, grid=grid)]

    return (fr_pair("projection x evaluation", "ambient, at D_t(x_t)")
            + fr_pair("projection x evaluation", "exact, at D_t(x_t)", exact=True)
            + fr_pair("projection x evaluation", "ambient, at x_t", at="noisy")
            + fr_pair("projection x evaluation", "exact, at x_t", exact=True, at="noisy")
            + sum([fr_pair("k", f"k = {k}", k=k) for k in k_values(N)], [])
            + sum([fr_pair("q*", "no floor" if q is None else f"q* = {q:g}", q_target=q) for q in Q_VALUES], [])
            + sum([fr_pair("window start", f"start t = {t:g}", t_start=t) for t in T_STARTS], [])
            + sum([fr_pair("window end", f"end t = {t:g}", t_end=t) for t in T_ENDS], [])
            + fr_pair("controls", "FR energy tr Cov_q")
            + fr_pair("controls", "entropy, order 1: -sum q log q", kind="entropy")
            + fr_pair("controls", "entropy, order 2: 1 - sum q^2", kind="gini")
            + fr_pair("controls", "entropy, order inf: 1 - q_max", kind="qmax")
            + control("NN repulsion", "nn_repulsion")
            + control("random v1 (per-step length)", "random_v1")
            + control("SPELL (radius)", "spell", grid=SPELL_RADII))


def result_dir(N, w, seed):
    return RESULTS / f"N{N}_w{w:g}" / f"seed{seed}"


def ablate(N, w, seed):
    out = result_dir(N, w, seed)
    if (out / "runs.csv").exists():
        return f"N={N} w={w:g} seed={seed}: exists"
    torch.set_num_threads(1)
    torch.manual_seed(SAMPLING_SEED)
    out.mkdir(parents=True, exist_ok=True)
    run = S.load(N, checkpoint_dir(N, w, seed))
    start = time.perf_counter()

    cache = out / "samples.pt"
    samples = torch.load(cache, weights_only=True) if cache.exists() else {}   # key -> dict(x, seconds, ...)

    def cached(key, fn):
        if key not in samples:
            t0 = time.perf_counter()
            samples[key] = {**fn(), "seconds": time.perf_counter() - t0}
        return samples[key]

    def draw(sampler, kwargs, eta):   # identical configurations share samples
        return cached(f"{sampler} {sorted(kwargs.items())} eta={eta:g}",
                      lambda: dict(x=SAMPLERS[sampler](run, SAMPLING_SEED, N_SAMPLES, eta, **kwargs)))

    x_ref = cached("unguided", lambda: dict(x=S.unguided(run, SAMPLING_SEED, N_SAMPLES)))["x"]
    rows = []

    def record(cfg, eta, s, **extra):
        rows.append(dict(N=N, w=w, train_seed=seed, sampling_seed=SAMPLING_SEED, n_samples=N_SAMPLES,
                         sweep=cfg["sweep"], family=cfg["family"], variant=cfg["variant"], eta=eta, **extra,
                         **S.metrics(run, s["x"]), displacement=A.displacement(s["x"], x_ref), seconds=s["seconds"]))

    record(dict(sweep="reference", family="unguided", variant="unguided"), 0.0, samples["unguided"])
    for cfg in configs(N):
        for eta in cfg.get("grid") or ETAS:   # SPELL sweeps a radius in the same column
            record(cfg, eta, draw(cfg["sampler"], cfg["kwargs"], eta))
        torch.save(samples, cache)

    # random v2: step scale in [eta, 100 eta] matched to FR's (default configuration) displacement at each eta
    v2 = dict(sweep="controls", family="control", variant="random v2 (matched displacement)")
    for eta in ETAS:
        target = A.displacement(draw("fr_variant", A.BASELINE, eta)["x"], x_ref)

        def match():
            x, eta_r, _ = A.random_v2(run, SAMPLING_SEED, N_SAMPLES, target, x_ref, lo=eta, hi=100 * eta)
            return dict(x=x, eta_random=eta_r, fr_displacement=target)
        s = cached(f"random_v2 eta={eta:g}", match)
        record(v2, eta, s, eta_random=s["eta_random"], fr_displacement=s["fr_displacement"])
    torch.save(samples, cache)

    tmp = out / "runs.csv.tmp"   # runs.csv appears only once the model is complete
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(out / "runs.csv")
    return f"N={N} w={w:g} seed={seed}: {len(rows)} rows in {time.perf_counter() - start:.0f}s"


def _ablate(job):
    return ablate(*job)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, nargs="+", default=N_VALUES)
    p.add_argument("--w", type=float, nargs="+", default=W_VALUES)
    p.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    args = p.parse_args()
    jobs = list(itertools.product(args.N, args.w, args.seed))
    missing = [j for j in jobs if not (checkpoint_dir(*j) / f"score_normal_N{j[0]}.pt").exists()]
    if missing:
        sys.exit(f"{len(missing)} models not trained yet (run train.py first), e.g. N, w, seed = {missing[0]}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "settings.json").write_text(json.dumps(dict(
        sampling_seed=SAMPLING_SEED, n_samples=N_SAMPLES, etas=ETAS, spell_radii=SPELL_RADII,
        q_values=Q_VALUES, t_starts=T_STARTS, t_ends=T_ENDS,
        k_values={N: k_values(N) for N in N_VALUES}, fr_settings=S.FR_SETTINGS, baseline=A.BASELINE,
        torch=torch.__version__), indent=1))
    print(f"{len(jobs)} models, {args.workers} workers")
    with Pool(args.workers) as pool:
        for i, message in enumerate(pool.imap_unordered(_ablate, jobs), 1):
            print(f"[{i}/{len(jobs)}] {message}", flush=True)

    done = sorted(RESULTS.glob("N*_w*/seed*/runs.csv"))
    pd.concat([pd.read_csv(f) for f in done]).to_csv(RESULTS / "all_runs.csv", index=False)
    print(f"{len(done)} models -> {(RESULTS / 'all_runs.csv').relative_to(EXP)}")


if __name__ == "__main__":
    main()

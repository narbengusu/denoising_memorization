"""Run the AMG, Broken Memories and GeoSteer baselines on every model trained by train.py, as run_ablation.py does for FR.

Same models, sampling seed and sample count as run_ablation.py, so the frontiers are directly comparable:
  AMG (Chen, Liu and Xu 2024)       c3 over AMG_C3, whole trajectory; and c3 x window over AMG_WINDOWS
  Broken Memories (Huang et al.)    threshold scale, and band width gamma, each at both mitigation durations k
  GeoSteer (arXiv:2611.01775)       rho x window over sinusoid.GEOSTEER_RHOS and GEOSTEER_WINDOWS, K = 1, a = 1
Broken Memories is calibrated per model (512 unguided trajectories, cached as bm_stats.pt next to the results).

The AMG and Broken Memories grids below are a reduced version of the N = 20 benchmark sweeps of experiments/sinusoid/02_benchmark.ipynb,
thinned to the region that carried that benchmark's Pareto front (its operating points were AMG c3 = 5-10 with
window 0.4 and Broken Memories scale = 0.01 with gamma 0.25-2); outside it AMG does nothing or diverges and
Broken Memories is dominated. The full grids are in that notebook.

Writes results/N{N}_w{w}/seed{seed}/baselines.csv (one row per setting) and baseline_samples.pt (final samples), then
results/all_baselines.csv with every model's rows. Rows already in baselines.csv are kept as
they are and only missing settings are run (delete the file to redo a model).
No unguided reference row is written: 03_analysis.ipynb takes it from all_runs.csv (sweep = 'reference').

    python run_baselines.py                            # every model of the grid, in parallel
    python run_baselines.py --N 20 --w 2 --seed 0      # one model
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import pandas as pd
import torch

from run_ablation import N_SAMPLES, RESULTS, SAMPLING_SEED, result_dir
from train import EXP, N_VALUES, SEEDS, W_VALUES, checkpoint_dir

sys.path.insert(0, str(EXP.parents[2] / "src"))
from models import sinusoid as S, sinusoid_ablation as A  # noqa: E402

# AMG: c3 has no published value for this model; below this range it does nothing, above it samples leave the curve.
AMG_C3 = [0.5, 1, 5, 10, 25, 40]
# guided only while t/T <= window (not in the paper), which tolerates larger c3
AMG_WINDOWS = {0.2: [2, 5, 10, 20], 0.4: [2, 5, 10, 20], 0.6: [2, 5, 10, 20]}
# Broken Memories: the paper setting (scale, k, gamma) = (1, 10, 3) at 200 steps is in the grid below; the rest
# is beyond the paper. Every setting is run at both durations: mitigation over the first 10 steps and throughout.
BM_SCALES = [0.01, 0.1, 0.5, 1.0, 5.0]         # threshold scale, at gamma = 3
BM_GAMMAS = {0.01: [0.25, 0.5, 1, 2, 4]}       # band width gamma at the scale that carried the N = 20 front
BM_DURATIONS = [10, 200]                       # mitigation duration k, applied to every setting above
BM_GAMMA_DEFAULT = 3.0                         # the paper's band width, used by the threshold sweep


def configs():
    """(sweep, family, variant, strength, params) of every baseline setting; params feeds the sampler.
    The paper's Broken Memories setting is the threshold sweep's scale = 1 at k = 10."""
    out = [("AMG c3", "AMG", f"c3 = {c:g}", c, dict(c3=c, window=1.0)) for c in AMG_C3]
    out += [(f"AMG window = {w:g}", "AMG", f"c3 = {c:g}, window = {w:g}", c, dict(c3=c, window=w))
            for w, c3s in AMG_WINDOWS.items() for c in c3s]
    out += [(f"BM threshold, k = {k}", "Broken Memories", f"scale = {s:g}, k = {k}", s,
             dict(threshold_scale=s, duration=k, gamma=BM_GAMMA_DEFAULT))
            for k in BM_DURATIONS for s in BM_SCALES]
    out += [(f"BM gamma, scale = {s:g}, k = {k}", "Broken Memories", f"gamma = {g:g}, scale = {s:g}, k = {k}", g,
             dict(threshold_scale=s, duration=k, gamma=g))
            for k in BM_DURATIONS for s, gammas in BM_GAMMAS.items() for g in gammas]
    out += [(f"GeoSteer {sweep}", "GeoSteer", method.removeprefix("GeoSteer "), rho, dict(rho=rho, window=list(window)))
            for method, sweep, rho, window in S.geosteer_grid()]
    return [dict(sweep=sweep, family=family, variant=variant, strength=strength, params=params)
            for sweep, family, variant, strength, params in out]


def sample(run, family, params, bm_stats):
    if family == "AMG":
        return S.amg(run, SAMPLING_SEED, N_SAMPLES, params["c3"], params["window"])
    if family == "GeoSteer":
        return S.geosteer(run, SAMPLING_SEED, N_SAMPLES, steps=S.window_steps(run, *params["window"]), rho=params["rho"])
    return S.broken_memories(run, bm_stats, SAMPLING_SEED, N_SAMPLES, params["threshold_scale"],
                             params["duration"], params["gamma"])


def run_baselines(N, w, seed):
    out = result_dir(N, w, seed)
    old = pd.read_csv(out / "baselines.csv") if (out / "baselines.csv").exists() else pd.DataFrame()
    done = set(zip(old.family, old.variant)) if len(old) else set()
    todo = [cfg for cfg in configs() if (cfg["family"], cfg["variant"]) not in done]
    if not todo:
        return f"N={N} w={w:g} seed={seed}: exists"
    torch.set_num_threads(1)
    torch.manual_seed(SAMPLING_SEED)
    out.mkdir(parents=True, exist_ok=True)
    run = S.load(N, checkpoint_dir(N, w, seed))
    start = time.perf_counter()

    stats_file = out / "bm_stats.pt"
    if stats_file.exists():
        bm_stats, calibration_seconds = torch.load(stats_file, weights_only=False), float("nan")
    else:
        t0 = time.perf_counter()
        bm_stats = S.calibrate_bm(run)
        calibration_seconds = time.perf_counter() - t0
        torch.save(bm_stats, stats_file)

    cache = out / "baseline_samples.pt"
    samples = torch.load(cache, weights_only=True) if cache.exists() else {}   # key -> dict(x, seconds)
    x_ref = S.unguided(run, SAMPLING_SEED, N_SAMPLES)                          # pairing reference, as in run_ablation.py

    rows = []
    for cfg in todo:
        key = f"{cfg['family']} {sorted(cfg['params'].items())}"
        if key not in samples:
            t0 = time.perf_counter()
            x = sample(run, cfg["family"], cfg["params"], bm_stats)
            samples[key] = dict(x=x, seconds=time.perf_counter() - t0)
            torch.save(samples, cache)
        s = samples[key]
        rows.append(dict(N=N, w=w, train_seed=seed, sampling_seed=SAMPLING_SEED, n_samples=N_SAMPLES,
                         sweep=cfg["sweep"], family=cfg["family"], variant=cfg["variant"], strength=cfg["strength"],
                         params=json.dumps(cfg["params"]), **S.metrics(run, s["x"]),
                         displacement=A.displacement(s["x"], x_ref), seconds=s["seconds"],
                         calibration_seconds=calibration_seconds if cfg["family"] == "Broken Memories" else float("nan")))

    tmp = out / "baselines.csv.tmp"   # baselines.csv appears only once the model is complete
    pd.concat([old, pd.DataFrame(rows)]).to_csv(tmp, index=False)
    tmp.rename(out / "baselines.csv")
    return f"N={N} w={w:g} seed={seed}: {len(rows)} new rows in {time.perf_counter() - start:.0f}s"


def _run(job):
    return run_baselines(*job)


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
    (RESULTS / "baseline_settings.json").write_text(json.dumps(dict(
        sampling_seed=SAMPLING_SEED, n_samples=N_SAMPLES, amg_c3=AMG_C3, amg_windows=AMG_WINDOWS,
        bm_scales=BM_SCALES, bm_durations=BM_DURATIONS, bm_gammas=BM_GAMMAS, bm_gamma_default=BM_GAMMA_DEFAULT,
        geosteer_rhos=S.GEOSTEER_RHOS, geosteer_windows=S.GEOSTEER_WINDOWS,
        bm_calibration_samples=512, torch=torch.__version__), indent=1))
    print(f"{len(jobs)} models, {len(configs())} settings each, {args.workers} workers")
    with Pool(args.workers) as pool:
        for i, message in enumerate(pool.imap_unordered(_run, jobs), 1):
            print(f"[{i}/{len(jobs)}] {message}", flush=True)

    done = sorted(RESULTS.glob("N*_w*/seed*/baselines.csv"))
    pd.concat([pd.read_csv(f) for f in done]).to_csv(RESULTS / "all_baselines.csv", index=False)
    print(f"{len(done)} models -> {(RESULTS / 'all_baselines.csv').relative_to(EXP)}")


if __name__ == "__main__":
    main()

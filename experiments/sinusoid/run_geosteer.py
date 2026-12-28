"""Sample GeoSteer for 02_benchmark.ipynb: every setting of S.GEOSTEER_WINDOWS x S.GEOSTEER_RHOS on the N = 20 model,
with the notebook's 50 paired seeds and 100 samples.

Writes cache/geosteer_samples.pt, {(N, repetition, method): dict} in the format of cache/benchmark_samples.pt; the
notebook merges it, computes the metrics and draws the figures. Existing settings are kept, missing ones are drawn.
The unguided samples of every seed are also drawn, under the method 'Unguided check': the notebook compares them with
its own cached ones, to verify that this machine reproduces the sampler noise of the other methods.

    python run_geosteer.py
"""
import sys
import time
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parents[1] / "src"))
from models import sinusoid as S  # noqa: E402

N, N_SAMPLES = 20, 100
SEEDS = [20260930 + i for i in range(50)]   # as 02_benchmark.ipynb
OUT = EXP / "cache" / "geosteer_samples.pt"


def main():
    torch.set_num_threads(1)
    run = S.load(N)
    samples = torch.load(OUT, weights_only=False) if OUT.exists() else {}
    OUT.parent.mkdir(exist_ok=True)

    def record(repetition, method, family, sweep, strength, params, fn):
        key = (N, repetition, method)
        if key in samples:
            return
        start = time.perf_counter()
        x = fn()
        samples[key] = dict(x=x, seed=SEEDS[repetition], family=family, sweep=sweep, strength=strength,
                            seconds=time.perf_counter() - start, peak_gpu_mb=float("nan"),
                            score_evals_per_sample=run["n_steps"], amg_form=None, params=params)

    for repetition, seed in enumerate(SEEDS):
        record(repetition, "Unguided check", "check", "check", 1.0, {}, lambda: S.unguided(run, seed, N_SAMPLES))
        for method, sweep, rho, window in S.geosteer_grid():
            record(repetition, method, "GeoSteer", sweep, rho, dict(rho=rho, window=list(window)),
                   lambda: S.geosteer(run, seed, N_SAMPLES, steps=S.window_steps(run, *window), rho=rho))
        tmp = OUT.with_suffix(".tmp")
        torch.save(samples, tmp)
        tmp.rename(OUT)
        print(f"repetition {repetition + 1}/{len(SEEDS)}: {len(samples)} sample sets", flush=True)


if __name__ == "__main__":
    main()

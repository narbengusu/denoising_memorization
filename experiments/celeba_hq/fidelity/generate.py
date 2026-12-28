"""Paired CelebA-HQ generations (unguided, FR, Bayesian FR, AMG, Broken Memories, GeoSteer) from the same seeds.

Same seed = same starting noise in every method, so each guided sample has an unguided twin. Resumable: seeds already
in cache/{run}.pt are skipped, so raising --n only generates the new seeds (each seed's sample depends only on its
seed, not on --n). A samples/{run}/ dir with PNGs but no cached samples is refused (move it aside). A cache whose
settings differ is never discarded (the script exits; --force-discard overrides).

    .venv/bin/python experiments/celeba_hq/fidelity/generate.py --n 10000                       # reported FR runs
    .venv/bin/python experiments/celeba_hq/fidelity/generate.py --n 10000 --methods amg bm geosteer

Run names (see fr_runs): fr_q0.99 (FR) and fr_dirknn1_q0.99 (Bayesian FR), each in its own results folder (q0.99,
dirknn1_q0.99). Non-default --window-lo/--window-hi/--eta prefix the name with lo.._hi.._eta.. (own cache, samples and
results dirs).

Writes cache/{run}.pt (and cache/bm_stats.pt for bm), samples/{run}/{seed:06d}.png, results/{tag}/per_seed.csv,
summary.csv, grid.png.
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from models import celeba_hq_edm as E  # noqa: E402
from baselines import broken_memories as bm, geosteer as gs  # noqa: E402

EXP = Path(__file__).resolve().parent
CACHE, SAMPLES, RESULTS = EXP / "cache", EXP / "samples", EXP / "results"

FR_SETTINGS = dict(E.FR_SETTINGS)
METHODS = ["unguided", "fr", "bayes_fr"]
BASELINES = ["amg", "bm", "geosteer"]
# Baseline operating points: AMG c3 = 10; Broken Memories threshold scale 0.1, k = 32, gamma = 1.
BASELINE_SETTINGS = {"amg": {"c3": 10.0}, "bm": {"threshold_scale": 0.1, "mild_steps": 32, "gamma": 1.0},
                     # GeoSteer: canonical reflection on FR's window (progress 0.35-1, 21 of 32 steps), power iteration
                     "geosteer": {"window_lo": E.FR_SETTINGS["window_lo"], "window_hi": E.FR_SETTINGS["window_hi"],
                                  "a": gs.A, "rho": gs.RHO, "h": gs.H, "power_iters": gs.POWER_ITERS,
                                  "warm_iters": gs.WARM_ITERS}}
# seeds 0-49 minus the known memorized ones; only non-memorized trajectories are kept
BM_CALIBRATION = {"seeds": [s for s in range(50) if s not in [12, 22, 24, 0, 20, 6, 15, 21, 11, 7]], "std_floor": 1e-5}
SEED_START = 10_000  # seeds below ~150 were used for screening and calibration


FORCE_DISCARD = False   # set by --force-discard; otherwise a settings mismatch with an existing cache is an error


def effective(method, settings):
    """The settings that change the samples. Unused prior keys are dropped so caches still match."""
    if settings is None:
        return None
    s = dict(settings)
    uses_prior = s.get("prior") == "dirichlet_knn"
    s.pop("dirichlet_alpha", None); s.pop("B_bootstrap", None); s.pop("renorm", None)
    if not uses_prior:
        s.pop("prior", None); s.pop("prior_alpha", None); s.pop("prior_draw", None)
    return s


def fr_runs(methods, window, q_target, prior_alpha):
    """{results tag: {run name: (method, settings)}} for FR and Bayesian FR.

    Default: FR_SETTINGS (q* = 0.99); Bayesian FR = per-seed Dirichlet(prior_alpha) prior renormalized in the k-NN
    group. Run names: fr_q0.99 and fr_dirknn1_q0.99, each in its own results folder (q0.99, dirknn1_q0.99)."""
    fr_methods = [m for m in methods if m in ("fr", "bayes_fr")]
    if not fr_methods:
        return {}
    wtag = "" if all(FR_SETTINGS[k] == v for k, v in window.items()) else "lo{window_lo:g}_hi{window_hi:g}_eta{eta:g}".format(**window)
    groups = {}
    for m in fr_methods:
        settings, parts = {**FR_SETTINGS, **window, "q_target": q_target}, []
        if m == "bayes_fr":
            settings.update(prior="dirichlet_knn", prior_alpha=float(prior_alpha), prior_draw=0)
            parts.append(f"dirknn{prior_alpha:g}")
        parts.append(f"q{q_target:g}")
        tag = "_".join(([wtag] if wtag else []) + parts)
        groups[tag] = {"unguided": ("unguided", None), f"fr_{tag}": ("fr", settings)}
    return groups


def runs(methods, window, **fr_options):
    """{results tag: {run name: (method, settings)}}: FR runs from fr_runs, AMG in "amg", BM in "bm", GeoSteer in
    "geosteer" (own folders, so they can run as separate jobs). Unguided joins every group (cached)."""
    groups = fr_runs(methods, window, **fr_options)
    if methods == ["unguided"]:
        groups = {"paper": {"unguided": ("unguided", None)}}
    for m in ("amg", "bm", "geosteer"):
        if m in methods:
            groups[m] = {"unguided": ("unguided", None), m: (m, BASELINE_SETTINGS[m])}
    return groups


def bm_stats(model, device):
    """Broken Memories' per-step norm statistics from the non-memorized unguided calibration seeds (cached)."""
    path = CACHE / "bm_stats.pt"
    signature = {"device": device, "model": file_signature(model["ckpt_path"]), **BM_CALIBRATION}
    cached = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else {}
    if cached.get("signature") == signature:
        return cached["stats"]
    normal = []
    for seed in BM_CALIBRATION["seeds"]:
        endpoint, trace = E.norm_trace(model, seed)
        if E.memorization(model, endpoint)["ratio"] >= E.RATIO_THRESHOLD:
            normal.append(trace)
    print(f"Broken Memories: {len(normal)} of {len(BM_CALIBRATION['seeds'])} calibration trajectories are non-memorized",
          flush=True)
    stats = bm.calibrate({name: torch.stack([t[name] for t in normal]) for name in bm.NORMS},
                         std_floor=BM_CALIBRATION["std_floor"])
    torch.save({"signature": signature, "stats": stats}, path)
    return stats


def sample(model, method, settings, seed):
    if method == "unguided":
        return E.unguided(model, seed)
    if method == "amg":
        return E.amg(model, seed, settings["c3"])
    if method == "geosteer":
        steps = [st for st in range(E.N_STEPS) if E.driver.guidance_window(st + 1, E.N_STEPS, settings["window_lo"],
                                                                         settings["window_hi"], 1)]
        return E.geosteer(model, seed, steps, settings["a"], settings["rho"])
    if method == "bm":
        return E.broken_memories(model, seed, bm_stats(model, model["device"]), settings["threshold_scale"],
                                 settings["mild_steps"], settings["gamma"])
    return E.fr(model, seed, bayesian=settings.get("prior") == "dirichlet_knn", settings=settings)


def file_signature(path):
    stat = Path(path).resolve().stat()
    return {"path": str(Path(path).resolve()), "size": stat.st_size}


def generate(model, name, method, settings, seeds, device, save_every=10):
    shard = os.environ.get("CACHE_SHARD", "") if method != "unguided" else ""   # parallel seed-range jobs, merged later
    path = CACHE / f"{name}{shard}.pt"
    signature = {"version": 1, "device": device, "model": file_signature(model["ckpt_path"]), "settings": effective(method, settings)}
    cache = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else {}
    cached = cache.get("signature")
    if cached is not None:
        cached = {**cached, "settings": effective(method, cached.get("settings"))}
    if cached is not None and cached != signature and {**cached, "device": device} == signature \
            and all(s in cache["z"] for s in seeds):
        return cache   # complete run made on another device: read-only use (e.g. unguided next to a CPU job)
    if cached != signature:
        if cache:
            if not FORCE_DISCARD:
                sys.exit(f"{name}: settings differ from cache/{name}.pt ({len(cache.get('z', {}))} samples); "
                         "refusing to discard it (pass --force-discard to overwrite)")
            print(f"{name}: settings changed, discarding {len(cache.get('z', {}))} cached samples", flush=True)
        cache = {"signature": signature, "z": {}, "active_steps": {}, "sec_per_sample": {}}
    out_dir = SAMPLES / name
    if not cache["z"] and not shard and out_dir.is_dir() and any(out_dir.glob("*.png")):
        # PNGs without a cache: made elsewhere (e.g. on another device) or by an older cache. Never mix them in.
        sys.exit(f"{name}: samples/{name}/ has {len(list(out_dir.glob('*.png')))} PNGs but cache/{name}.pt has no "
                 f"samples; move samples/{name}/ aside (it may hold images from another device) and rerun")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds if s not in cache["z"]]
    t_start = time.perf_counter()
    for j, s in enumerate(todo, 1):
        t0 = time.perf_counter()
        r = sample(model, method, settings, s)
        dt = time.perf_counter() - t0           # sampling only; decoding is not counted
        cache["z"][s], cache["active_steps"][s], cache["sec_per_sample"][s] = r["z"][0], int(r["active"].sum()), dt
        Image.fromarray(E.decode(model, r["z"]).permute(1, 2, 0).numpy()).save(out_dir / f"{s:06d}.png")
        if j % save_every == 0 or j == len(todo):
            torch.save(cache, path)
            left_h = (time.perf_counter() - t_start) / j * (len(todo) - j) / 3600
            print(f"{name}: seed {s}, {dt:.1f}s/sample, {j}/{len(todo)}, ~{left_h:.2f} h left", flush=True)
    return cache


def load_png(name, seed):
    return np.asarray(Image.open(SAMPLES / name / f"{seed:06d}.png").convert("RGB"), dtype=np.float32) / 127.5 - 1


def summarize(model, caches, seeds, out):
    per_seed = []
    for name, c in caches.items():
        mem = [E.memorization(model, c["z"][s].unsqueeze(0)) for s in seeds]
        row = {"method": name, "seed": seeds, "ratio": [r["ratio"] for r in mem], "d1": [r["d1"] for r in mem],
               "nn_idx": [r["nn_idx"] for r in mem], "memorized": [r["is_memorized"] for r in mem],
               "active_steps": [c["active_steps"][s] for s in seeds],
               "sec_per_sample": [c["sec_per_sample"][s] for s in seeds]}
        if "unguided" in caches:  # RMS distance to the unguided twin: latent, and decoded pixels in [-1, 1]
            row["rms_disp_latent"] = [(c["z"][s] - caches["unguided"]["z"][s]).pow(2).mean().sqrt().item() for s in seeds]
            row["rms_disp_pixel"] = [float(np.sqrt(((load_png(name, s) - load_png("unguided", s)) ** 2).mean()))
                                     for s in seeds]
        per_seed.append(pd.DataFrame(row))
    per_seed = pd.concat(per_seed, ignore_index=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)

    agg = {"n": ("seed", "size"), "sec_per_sample": ("sec_per_sample", "mean"), "active_steps": ("active_steps", "mean"),
           "mem_rate": ("memorized", "mean"), "ratio_median": ("ratio", "median")}
    if "rms_disp_pixel" in per_seed:
        agg["rms_disp_latent"] = ("rms_disp_latent", "mean")
        agg["rms_disp_pixel"] = ("rms_disp_pixel", "mean")
    summary = per_seed.groupby("method", sort=False).agg(**agg)
    summary["hours_100"] = summary.sec_per_sample * 100 / 3600
    summary["hours_500"] = summary.sec_per_sample * 500 / 3600
    summary.to_csv(out / "summary.csv")
    print(summary.round(3).to_string())
    print(f"N=500, these methods: {summary.hours_500.sum():.1f} h (sampling only)")
    return per_seed


def grid(caches, per_seed, seeds, out, n_cols=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = seeds[:n_cols]
    fig, axes = plt.subplots(len(caches), len(show), figsize=(1.6 * len(show), 1.8 * len(caches)), squeeze=False)
    for r, name in enumerate(caches):
        rows = per_seed[per_seed.method == name].set_index("seed")
        for c, s in enumerate(show):
            ax = axes[r, c]
            ax.imshow(Image.open(SAMPLES / name / f"{s:06d}.png")); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{s}: {rows.ratio[s]:.2f}{'*' if rows.memorized[s] else ''}", fontsize=6)
            if c == 0:
                ax.set_ylabel(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "grid.png", dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n", type=int, default=10, help="number of seeds")
    p.add_argument("--seed-start", type=int, default=SEED_START)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS + BASELINES)
    p.add_argument("--window-lo", type=float, default=FR_SETTINGS["window_lo"], help="guidance starts at this progress")
    p.add_argument("--window-hi", type=float, default=FR_SETTINGS["window_hi"], help="guidance stops at this progress")
    p.add_argument("--eta", type=float, default=FR_SETTINGS["eta"])
    p.add_argument("--q-target", type=float, default=FR_SETTINGS["q_target"], help="FR q* (default 0.99)")
    p.add_argument("--prior-alpha", type=float, default=FR_SETTINGS["prior_alpha"],
                   help="Bayesian FR: Dirichlet alpha of the per-seed prior (default 1)")
    p.add_argument("--force-discard", action="store_true", help="allow overwriting a cache whose settings differ")
    args = p.parse_args()
    global FORCE_DISCARD
    FORCE_DISCARD = args.force_discard
    window = {"window_lo": args.window_lo, "window_hi": args.window_hi, "eta": args.eta}
    groups = runs(args.methods, window, q_target=args.q_target, prior_alpha=args.prior_alpha)

    device = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu")
    seeds = list(range(args.seed_start, args.seed_start + args.n))
    for d in (CACHE, SAMPLES, RESULTS):
        d.mkdir(exist_ok=True)
    print(f"device={device}, seeds {seeds[0]}-{seeds[-1]}, results -> {', '.join(groups)}", flush=True)
    for plan in groups.values():
        for name, (_, settings) in plan.items():
            print(f"{name}: {settings}", flush=True)

    t0 = time.perf_counter()
    model = E.load(device)
    print(f"model + {len(model['X_train'])} training latents loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    for tag, plan in groups.items():
        out = RESULTS / tag
        out.mkdir(exist_ok=True)
        caches = {name: generate(model, name, method, settings, seeds, device) for name, (method, settings) in plan.items()}
        per_seed = summarize(model, caches, seeds, out)
        grid(caches, per_seed, seeds, out)
        print(f"-> {CACHE.relative_to(ROOT)}, {SAMPLES.relative_to(ROOT)}, {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

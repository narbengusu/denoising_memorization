"""Six memorization baselines on the SD v1.4 eta-ladder draws: 20 prompts x 10 draws, paired with the FR ladder run.

Draws (identical to the ladder run of multiprompt_delayed.py, tag LADDER_TAG below, so every baseline draw is paired with
the unguided, FR ladder and BFR ladder draws of the same seeds): per prompt, initial latent = the prompt's copy seed s
(summary cache/multiprompt_delayed/summary/<key><LADDER_TAG>.json, field copy_seed; fp16 CPU randn of s, then .float()),
DDPM step-noise seeds n = 0..9 (CPU generator), DDPM fixed_small, 50 steps, CFG 7.5, fp32 UNet + text encoder.
Reference copy = the unguided latent-s / noise-0 draw (cached, cache/multiprompt_delayed/<key>/unguided_init<s>_noise0.pt),
SSCD = descriptor dot product of the decoded images (src/evaluation/sscd.py), as multiprompt_delayed.py. The unguided
draws are read from that cache, never recomputed.

Atoms (as multiprompt_delayed.py `copyatom atoms=filt knn=15`): U of cache/neighbors_laion/<key>_filt.pt, rows
`atoms_kept` of the ladder FR file of draw 0 (the atoms with SSCD < 0.5 to the reference copy that the ladder run used;
checked against the summary's K), then the reference copy latent appended once as the last atom.

Baselines (src/baselines/, module defaults; see each module docstring):
- wen    wen.optimize_prompt_embedding at (x_T, t = 981) (Adam lr 0.05, <= 10 steps, l_target 1.5), then wen.sample with
         e* and mitigate=False. e* depends only on (prompt, x_T), so it is computed once per prompt (prep_wen.pt) and
         reused for the 10 noise seeds (same result as optimizing per draw: the optimization uses no random numbers).
- ren    ren.mitigate(unet, L) around the plain CFG DDPM loop (C = 1.25, summary tokens masked, mask_end=False).
- sail   sail.optimize_initial_latent on x_T ("code", alpha 0.05, l_thres 7.4 [normal-prompt median; paper 8.2], Adam lr 0.05, max 100 steps), once per
         prompt (prep_sail.pt), then the plain DDPM loop from x_sail with step-noise seed n.
- amg    amg_sd.sample (gating "code", c3 "code", c1 13, CFG 7.5). Bank: cache/neighbors_laion/<key>_nofilt.pt (all LAION
         neighbours, no SSCD filter, with captions; missing file = error), VAE reconstructions scored with SSCD
         (amg_sd.bank_from_latents), plus the reference copy (unguided noise-0 latent of the copy seed, caption = the
         prompt) appended once as the last bank image, as the FR ladder's copy atom; once per prompt
         (prep_amg_bank_copy.pt). AMG therefore descends SSCD to our evaluation reference: an oracle bank, generous
         to AMG (the official code allows user-supplied images in the bank, txt2img.py --urls).
- bm     Broken Memories, paper thresholds (tau_mild, tau_strong, gamma, k) = (3, 14, 3, 10), threshold scale 1.
         Calibration: 50 normal LAION captions (200 rows uniform without replacement, numpy default_rng(0), first 50
         valid: non-empty, not in data/sdv1_500_memorized.jsonl, not one of the 20 prompts here, no repeats),
         prompt j: initial latent seed = step-noise seed = 100 + j, std floor 1e-5. Computed once, in 5 parts of 10
         prompts (bm_calib_part<i>.pt, run in parallel by different workers), merged into bm_calibration.pt.
- geosteer  GeoSteer-DM, SD recipe (sd_geosteer.geosteer_draw): reflect the guidance residual eps_c - eps_u across
         the leading right singular vector of its Jacobian, a = 0.7, rho = -1, K = 1, power iteration 5 then 2 warm,
         h = 0.3; on all 50 steps (paper: DDIM indices 0-17). Direction seed 77777 + n.

Work units and locking (several workers on CPU and GPU nodes share the filesystem; first come wins):
- Unit = (prompt, method, draw): 1200 units. Per-draw units balance much better than (prompt, method): an AMG draw costs
  ~5x a plain draw on CPU, and a GPU worker can take any single draw. Shared per-prompt work (Wen e*, SAIL x_sail, AMG
  bank) and the BM calibration parts are "preps" with their own locks, computed on demand by the first worker
  that needs them; a unit whose prep is being computed by another worker is skipped and retried on the next pass.
- Order: the 5 BM calibration parts first, then prompt by prompt (KEYS order) the copy draws (unguided SSCD >= 0.5),
  methods in METHODS order, then the non-copy draws of all prompts (not scored; kept for the sheets/completeness).
  `first=amg,sail,wen` moves those methods' units to the front (keeps the rest of the order): used by the GPU workers,
  which are fastest at the backprop-heavy methods.
- Claim = os.mkdir(cache/baselines_multiprompt/locks/<unit>.lock) (atomic on NFS); info.json inside records host, pid,
  Slurm job id and time. Before working, the output is checked again. Outputs are written to a temp file in the same
  directory and renamed (os.replace), so a file that exists is complete. Locks are removed when the unit ends.
- Stale locks (worker killed, e.g. time limit): a lock is stale if its Slurm job is no longer running (squeue -j), or,
  without a job id, its pid is gone on the same host. Workers reclaim stale locks automatically at every pass (rename to
  a unique name, then delete). `clear-stale` does only that and exits (safe at any time from the login node).
- A worker stops claiming after hours=H (set below the Slurm limit) and exits when every unit is done or claimed by a
  live worker. A failing unit is logged to cache/baselines_multiprompt/errors/ and skipped by that worker.

Outputs (experiments/sd_memorization/):
    cache/baselines_multiprompt/<key>/<method>_init<s>_noise<n>.pt   z, image (uint8), sscd (to the reference copy),
        log, settings, prompt, seeds, device, library versions, seconds, worker
    cache/baselines_multiprompt/<key>/prep_{wen,sail,amg_bank}.pt
    cache/baselines_multiprompt/bm_prompts.json, bm_calib_part<i>.pt, bm_calibration.pt
Scores, table and sheets: baselines_multiprompt_report.py.

Seeds: initial latent s (copy seed, fp16 CPU draw), step noise n = 0..9 (CPU generator); BM calibration seeds 100..149,
BM prompt sample default_rng(0). Wen, SAIL, AMG optimizations use no random numbers.

Usage (from experiments/sd_memorization/):
    python baselines_multiprompt.py dry-run            # inputs + units (done / locked / pending); no SD loaded
    python baselines_multiprompt.py hours=21           # worker
    python baselines_multiprompt.py first=amg,sail,wen hours=5
    python baselines_multiprompt.py clear-stale
    options: keys=a,b  only=wen,ren  (restrict the unit list)
On CUDA the UNet runs fp32 without TF32, gradient checkpointing or attention slicing; elsewhere with gradient
checkpointing and attention slicing.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src" / "evaluation"))

KEYS = ("amg_ann_graham amg_van_gogh amg_captain_marvel amg_long_dark mv19 wb_vg_skull wb_morris_tulips "
        "wb_dore_rose wb_got_pinup wb_south_park wb_dreamfall wb_fez wb_musicians_games wb_daft_punk wb_dead_weather "
        "wb_passion_pit wb_sugar_skull wb_blue_fractal wb_eiffel_red wb_fall_forest").split()
LADDER_TAG = "_ladder0.1m3s0.15f0.05x0.3_copyatom_knn15_laionfilt"
METHODS = ["wen", "ren", "sail", "amg", "bm", "geosteer"]
N_DRAWS, N_STEPS, CFG, COPY_SSCD = 10, 50, 7.5, 0.5
# SAIL threshold recalibrated for our DDPM setup: median starting loss (code objective, t = 981) of the 50 normal
# BM-calibration prompts (seeds 100-149) = 7.38 (paper/code default 8.2, paper grid 7.6-9). One value for all prompts.
SAIL_L_THRES = 7.4
GEO_DIR_SEED = 77_777
BM_N_PROMPTS, BM_N_CANDIDATES, BM_PROMPT_SEED, BM_SEED_BASE, BM_STD_FLOOR = 50, 200, 0, 100, 1e-5
BM_PARTS = 5
MODEL = HERE / "pretrained/stable-diffusion-v1-4"
MPD = HERE / "cache/multiprompt_delayed"
LAION = HERE / "cache/neighbors_laion"
OUT = HERE / "cache/baselines_multiprompt"
LOCKS, ERRORS = OUT / "locks", OUT / "errors"
META = Path(os.environ.get("LAION_META", HERE / "data/laion2B-en-aesthetic"))
MEMORIZED = HERE / "data/sdv1_500_memorized.jsonl"

ARGS = [a.lstrip("-") for a in sys.argv[1:]]
DRY, CLEAR = "dry-run" in ARGS, "clear-stale" in ARGS
SEL_KEYS = next((a[5:].split(",") for a in ARGS if a.startswith("keys=")), KEYS)
SEL_METHODS = next((a[5:].split(",") for a in ARGS if a.startswith("only=")), METHODS)
FIRST = next((a[6:].split(",") for a in ARGS if a.startswith("first=")), [])
HOURS = next((float(a[6:]) for a in ARGS if a.startswith("hours=")), 1e9)
assert set(SEL_KEYS) <= set(KEYS) and set(SEL_METHODS) <= set(METHODS) and set(FIRST) <= set(METHODS)
T0 = time.time()
JOB = os.environ.get("SLURM_JOB_ID")
HOST, PID = socket.gethostname(), os.getpid()
BLOCKED = object()   # a prep is being computed by another live worker


# ---------------------------------------------------------------- inputs (no SD needed)
def summary(key):
    return json.loads((MPD / "summary" / f"{key}{LADDER_TAG}.json").read_text())


def unguided_path(key, cs, n):
    return MPD / key / f"unguided_init{cs}_noise{n}.pt"


def out_path(key, method, cs, n):
    return OUT / key / f"{method}_init{cs}_noise{n}.pt"


def load_atoms(key, cs, K):
    """LAION filt atoms kept by the ladder run + the reference copy as last atom: [K, 16384] float32 (CPU)."""
    filt = torch.load(LAION / f"{key}_filt.pt", weights_only=False)
    keep = torch.load(MPD / key / f"fr_init{cs}_noise0{LADDER_TAG}.pt", weights_only=False)["atoms_kept"]
    assert len(keep) + 1 == K, f"{key}: atoms_kept {len(keep)} + copy != summary K {K}"
    z_copy = torch.load(unguided_path(key, cs, 0), weights_only=False)["z"]
    return torch.cat([filt["U"][keep].float().flatten(1), z_copy.float().flatten(1)]), filt["prompt"]


def prompt_info():
    info = {}
    for key in KEYS:
        s = summary(key)
        info[key] = {"prompt": s["prompt"], "cs": s["copy_seed"], "K": s["K"],
                     "copy": [j for j, v in enumerate(s["sscd"]["unguided"]) if v >= COPY_SSCD]}
    return info


def units(info):
    """(kind, key, method, n): BM calibration parts, then copy draws prompt by prompt, then non-copy draws."""
    head = [("bm_part", None, "bm", i) for i in range(BM_PARTS)] if "bm" in SEL_METHODS else []
    copy, rest = [], []
    for key in SEL_KEYS:
        for n in range(N_DRAWS):
            for m in SEL_METHODS:
                (copy if n in info[key]["copy"] else rest).append(("draw", key, m, n))
    body = copy + rest
    body = [u for u in body if u[2] in FIRST] + [u for u in body if u[2] not in FIRST]   # stable
    return head + body


def unit_name(u):
    kind, key, m, n = u
    return f"bm_calib_part{n}" if kind == "bm_part" else f"{key}__{m}__n{n}"


def unit_output(u, info):
    kind, key, m, n = u
    return OUT / f"bm_calib_part{n}.pt" if kind == "bm_part" else out_path(key, m, info[key]["cs"], n)


# ---------------------------------------------------------------- locks
_alive_cache = {}


def job_alive(job):
    if job in _alive_cache:
        return _alive_cache[job]
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            alive = r.stdout.strip() not in ("", "PENDING")   # RUNNING, COMPLETING, CONFIGURING, SUSPENDED
        else:
            alive = "Invalid job id" not in r.stderr        # unknown error: assume alive (never steal on doubt)
    except (OSError, subprocess.TimeoutExpired):
        alive = True
    _alive_cache[job] = alive
    return alive


def lock_info(lk):
    try:
        return json.loads((lk / "info.json").read_text())
    except (OSError, ValueError):
        return None


def lock_stale(lk):
    info = lock_info(lk)
    if info is None:   # just created (info not yet written) unless old
        try:
            return time.time() - lk.stat().st_mtime > 600
        except OSError:
            return False
    if info.get("job"):
        if info["job"] == JOB and info.get("pid") != PID and info.get("host") == HOST:
            return True    # an earlier process of this same job
        return info["job"] != JOB and not job_alive(info["job"])
    if info.get("host") == HOST:
        try:
            os.kill(info["pid"], 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
    return False           # local run on another host: never stolen automatically


def reclaim_stale(verbose=True):
    """Remove stale locks (rename to a unique name first, so two workers never delete a fresh lock)."""
    n = 0
    if not LOCKS.exists():
        return 0
    for lk in sorted(LOCKS.glob("*.lock")):
        before = lock_info(lk)
        if not lock_stale(lk):
            continue
        trash = LOCKS / f"{lk.name}.stale.{uuid.uuid4().hex}"
        try:
            os.rename(lk, trash)
        except OSError:
            continue
        if lock_info(trash) != before:        # someone replaced it in between: put it back
            try:
                os.rename(trash, lk)
            except OSError:
                pass
            continue
        shutil.rmtree(trash, ignore_errors=True)
        n += 1
        if verbose:
            print(f"  reclaimed stale lock {lk.name} ({before})", flush=True)
    for t in LOCKS.glob("*.stale.*"):   # leftovers of interrupted reclaims
        if time.time() - t.stat().st_mtime > 600:
            shutil.rmtree(t, ignore_errors=True)
    return n


def claim(name):
    LOCKS.mkdir(parents=True, exist_ok=True)
    lk = LOCKS / f"{name}.lock"
    try:
        os.mkdir(lk)
    except FileExistsError:
        return None
    (lk / "info.json").write_text(json.dumps({"host": HOST, "pid": PID, "job": JOB, "unit": name,
                                              "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
    return lk


def release(lk):
    shutil.rmtree(lk, ignore_errors=True)


def locked_by_live(name):
    lk = LOCKS / f"{name}.lock"
    return lk.exists() and not lock_stale(lk)


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{HOST}.{PID}"
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=1))
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def ensure(name, path, compute, load):
    """Prep result: load if present; else compute under its own lock; BLOCKED if another live worker holds it."""
    if path.exists():
        return load(path)
    lk = claim(name)
    if lk is None:
        return BLOCKED
    try:
        if not path.exists():
            if compute() is BLOCKED:
                return BLOCKED
        return load(path)
    finally:
        release(lk)


def load_json(p):
    return json.loads(p.read_text())


def load_pt(p):
    return torch.load(p, weights_only=False)


# ---------------------------------------------------------------- dry run
def dry_run():
    import importlib
    problems = []
    for p in (MODEL / "unet", MODEL / "vae", MODEL / "text_encoder", MEMORIZED):
        if not p.exists():
            problems.append(f"missing {p}")
    if not (OUT / "bm_prompts.json").exists() and not list(META.glob("part-*.parquet")):
        problems.append(f"no LAION metadata in {META} (BM prompts)")
    for mod in ("pyarrow.parquet", "baselines.wen", "baselines.ren", "baselines.sail", "baselines.amg_sd",
                "baselines.broken_memories", "baselines.geosteer",
                "sd_geosteer", "sscd", "diffusers", "transformers"):
        try:
            importlib.import_module(mod)
        except Exception as e:   # noqa: BLE001
            problems.append(f"import {mod}: {e!r}")
    info = {}
    print(f"{'key':19s} cs  K   copy  unguided0-9 fr0-9 bfr0-9 filt(kept) nofilt(K, captions) prompt-check")
    for key in KEYS:
        try:
            s = summary(key)
        except OSError:
            problems.append(f"{key}: no ladder summary")
            continue
        cs, K = s["copy_seed"], s["K"]
        copy = [j for j, v in enumerate(s["sscd"]["unguided"]) if v >= COPY_SSCD]
        info[key] = {"prompt": s["prompt"], "cs": cs, "K": K, "copy": copy}
        nu = sum(unguided_path(key, cs, n).exists() for n in range(N_DRAWS))
        nf = sum((MPD / key / f"fr_init{cs}_noise{n}{LADDER_TAG}.pt").exists() for n in range(N_DRAWS))
        nb = sum((MPD / key / f"bfr_init{cs}_noise{n}{LADDER_TAG}.pt").exists() for n in range(N_DRAWS))
        try:
            atoms, p_filt = load_atoms(key, cs, K)
            filt_s = f"{len(atoms) - 1}+copy"
        except Exception as e:   # noqa: BLE001
            filt_s, p_filt = "ERR", None
            problems.append(f"{key}: atoms: {e!r}")
        nof = LAION / f"{key}_nofilt.pt"
        if nof.exists():
            b = torch.load(nof, weights_only=False)
            ok = (b.get("prompt") == s["prompt"] and b.get("version") == "nofilt" and b.get("captions") is not None
                  and len(b["captions"]) == len(b["U"]))
            nof_s = f"{len(b['U'])}, {'ok' if ok else 'BAD'}"
            if not ok:
                problems.append(f"{key}: nofilt bank prompt/version/captions mismatch")
        else:
            nof_s = "MISSING"
            problems.append(f"{key}: missing {nof}")
        pc = "ok" if p_filt == s["prompt"] else "MISMATCH"
        if nu < N_DRAWS or nf < N_DRAWS or nb < N_DRAWS or pc != "ok":
            problems.append(f"{key}: unguided {nu}/10, fr {nf}/10, bfr {nb}/10, prompt {pc}")
        print(f"{key:19s} {cs:2d} {K:4d} {len(copy):4d}  {nu:5d}      {nf:4d}  {nb:4d}   {filt_s:>10s} {nof_s:>14s} {pc}")
    if len(info) < len(KEYS):
        print("\n".join(problems))
        return
    us = units(info)
    done = [u for u in us if unit_output(u, info).exists()]
    locked = [u for u in us if u not in done and (LOCKS / f"{unit_name(u)}.lock").exists()]
    print(f"\nunits: {len(us)} ({sum(u[0] == 'draw' for u in us)} draws = {len(SEL_KEYS)} prompts x {N_DRAWS} x "
          f"{len(SEL_METHODS)} methods, + {sum(u[0] == 'bm_part' for u in us)} BM calibration parts); "
          f"copy-draw units {sum(u[0] == 'draw' and u[3] in info[u[1]]['copy'] for u in us)}")
    print(f"done {len(done)}, locked {len(locked)}, pending {len(us) - len(done) - len(locked)}")
    print("first units: " + ", ".join(unit_name(u) for u in us[:8]) + (f"   (first={','.join(FIRST)})" if FIRST else ""))
    print("locks: " + (", ".join(p.name for p in sorted(LOCKS.glob("*.lock"))) if LOCKS.exists() else "none"))
    print("problems:\n  " + "\n  ".join(problems) if problems else "problems: none")


# ---------------------------------------------------------------- worker
def sample_bm_prompts():
    """As vg_baselines.sample_bm_prompts (also excluding the 20 prompts here)."""
    import pyarrow.parquet as pq
    files = sorted(META.glob("part-*.parquet"))
    if not files:
        sys.exit(f"no LAION metadata in {META}: needed for the Broken Memories calibration prompts")
    counts = np.array([pq.ParquetFile(p).metadata.num_rows for p in files])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rows = np.random.default_rng(BM_PROMPT_SEED).choice(int(counts.sum()), size=BM_N_CANDIDATES, replace=False)
    where = [(int(np.searchsorted(starts, r, side="right") - 1), int(r)) for r in rows]
    by_file = {}
    for fi, r in where:
        by_file.setdefault(fi, []).append(r - int(starts[fi]))
    text = {}
    for fi, local in by_file.items():
        col = pq.read_table(files[fi], columns=["TEXT"]).column("TEXT").take(local).to_pylist()
        text.update({(fi, lr): c for lr, c in zip(local, col)})
    memorized = [json.loads(line)["caption"] for line in MEMORIZED.read_text().splitlines() if line.strip()]
    ours = [summary(k)["prompt"] for k in KEYS]
    excluded = set(memorized) | {" ".join(c.lower().split()) for c in memorized}
    excluded |= set(ours) | {" ".join(c.lower().split()) for c in ours}
    chosen, seen = [], set()
    for fi, r in where:
        c = text[fi, r - int(starts[fi])]
        norm = " ".join((c or "").lower().split())
        if not norm or c in excluded or norm in excluded or norm in seen:
            continue
        seen.add(norm)
        chosen.append({"caption": c, "file": files[fi].name, "row": r - int(starts[fi]), "global_row": int(r)})
        if len(chosen) == BM_N_PROMPTS:
            break
    if len(chosen) < BM_N_PROMPTS:
        sys.exit(f"only {len(chosen)} valid captions among {BM_N_CANDIDATES} sampled rows; raise BM_N_CANDIDATES")
    atomic_save({"meta": str(META), "seed": BM_PROMPT_SEED, "n_candidates": BM_N_CANDIDATES,
                 "total_rows": int(counts.sum()), "rule": "first valid captions of a uniform row sample (non-empty, not "
                 "in sdv1_500_memorized.jsonl, not one of the 20 ladder prompts, no repeats)", "prompts": chosen},
                OUT / "bm_prompts.json")
    print(f"BM prompts: {len(chosen)} captions", flush=True)


def worker(info):
    import diffusers
    import transformers
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from diffusers.utils.torch_utils import randn_tensor
    from baselines import amg_sd, broken_memories as bm, ren, sail, wen
    import sd_geosteer as sg
    import sscd

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":   # exact fp32 (no TF32), as multiprompt_delayed.py
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    versions = {"device": device, "torch": str(torch.__version__), "diffusers": diffusers.__version__,
                "transformers": transformers.__version__, "threads": torch.get_num_threads(),
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}
    worker_id = {"host": HOST, "job": JOB, "pid": PID}
    dt = torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dt, safety_checker=None,
                                                   requires_safety_checker=False).to(device)
    unet, vae = pipe.unet, pipe.vae
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    if device != "cuda":
        unet.enable_gradient_checkpointing()
        pipe.enable_attention_slicing()
    sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler", variance_type="fixed_small", clip_sample=False)
    sched.set_timesteps(N_STEPS)
    TIMESTEPS = [int(t) for t in sched.timesteps]
    ABAR = sched.alphas_cumprod.to(device)
    sscd_model = sscd.load_model(device)
    for p in sscd_model.parameters():
        p.requires_grad_(False)
    print(f"worker {HOST} job {JOB} pid {PID} on {device} ({versions['threads']} threads), "
          f"model loaded in {time.time() - T0:.0f}s", flush=True)

    per_key = {}

    def ctx(key):
        """Prompt embeddings, atoms and reference-copy descriptor (cached per worker)."""
        if key not in per_key:
            per_key.clear()
            I = info[key]
            cond, uncond = pipe.encode_prompt(I["prompt"], device, 1, True)
            atoms, _ = load_atoms(key, I["cs"], I["K"])
            per_key[key] = {"cond": cond, "uncond": uncond, "emb": torch.cat([uncond, cond]),
                            "atoms": atoms.to(device),
                            "ref_feat": feat(decode(torch.load(unguided_path(key, I["cs"], 0), weights_only=False)["z"]))}
        return per_key[key]

    def eps(x, t, emb):
        e_u, e_c = unet(torch.cat([x, x]).to(dt), t, encoder_hidden_states=emb).sample.float().chunk(2)
        return e_u + CFG * (e_c - e_u)

    def init_latent(seed):
        return randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(seed),
                            device=torch.device(device), dtype=torch.float16).float()

    @torch.no_grad()
    def sample(x, noise_seed, emb):
        gen = torch.Generator("cpu").manual_seed(noise_seed)
        for t in TIMESTEPS:
            x = sched.step(eps(x, t, emb), t, x, generator=gen).prev_sample
        return x

    @torch.no_grad()
    def decode(z):
        x = ((vae.decode(z.to(device).float() / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        return (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    def feat(img):
        return sscd.descriptors(sscd_model, [img], device, 1).float()[0]

    # ---- preps
    def prep_wen(key):
        p = OUT / key / "prep_wen.pt"

        def compute():
            t0, c = time.perf_counter(), ctx(key)
            e_star, o = wen.optimize_prompt_embedding(unet, init_latent(info[key]["cs"]), TIMESTEPS[0], c["cond"],
                                                      c["uncond"])
            atomic_save({"e_star": e_star.cpu(), "reached": bool(o["reached"][0]), "n_updates": int(o["n_updates"][0]),
                         "loss_before_updates": [float(v[0]) for v in o["loss"]], "final_loss": float(o["final_loss"][0]),
                         "settings": {"lr": wen.LR, "iters": wen.ITERS, "l_target": wen.TARGET_LOSS},
                         "seconds": time.perf_counter() - t0, "worker": worker_id, **versions}, p)
            print(f"  [{key}] prep wen: {time.perf_counter() - t0:.0f}s", flush=True)
        return ensure(f"{key}__prep_wen", p, compute, load_pt)

    def prep_sail(key):
        p = OUT / key / "prep_sail.pt"

        def compute():
            t0, c, x_T = time.perf_counter(), ctx(key), init_latent(info[key]["cs"])
            x_sail, s = sail.optimize_initial_latent(unet, x_T, TIMESTEPS[0], c["uncond"], c["cond"],
                                                     l_thres=SAIL_L_THRES)
            atomic_save({"x_sail": x_sail.detach().cpu(), "accepted": bool(s["accepted"][0]), "steps": int(s["steps"][0]),
                         "loss": float(s["loss"][0]), "sharp": float(s["sharp"][0]), "prior": float(s["prior"][0]),
                         "history": [float(h[0]) for h in s["history"]],
                         "latent_shift": float((x_sail.detach() - x_T).norm()),
                         "settings": {k: s[k] for k in ("objective", "alpha", "l_thres", "lr", "max_steps", "delta",
                                                        "direction_at_init")},
                         "seconds": time.perf_counter() - t0, "worker": worker_id, **versions}, p)
            print(f"  [{key}] prep sail: {int(s['steps'][0])} steps, {time.perf_counter() - t0:.0f}s", flush=True)
        return ensure(f"{key}__prep_sail", p, compute, load_pt)

    def prep_amg(key):
        p = OUT / key / "prep_amg_bank_copy.pt"

        def compute():
            t0 = time.perf_counter()
            f = LAION / f"{key}_nofilt.pt"
            if not f.exists():
                raise FileNotFoundError(f"AMG bank {f} missing (laion_neighbors.py keys={key})")
            b = torch.load(f, weights_only=False)
            assert b["prompt"] == info[key]["prompt"] and b["version"] == "nofilt", f"{f} is not {key} nofilt"
            z_copy = torch.load(unguided_path(key, info[key]["cs"], 0), weights_only=False)["z"].float().reshape(1, 4, 64, 64)
            U = torch.cat([b["U"].float(), z_copy.to(b["U"].device)])
            bank = amg_sd.bank_from_latents(U, vae, sscd_model, device,
                                            captions=list(b["captions"]) + [info[key]["prompt"]])
            atomic_save({"desc": bank.desc.cpu(), "captions": list(bank.captions),
                         "source": f"{f.name} + copy (unguided noise 0)", "copy_in_bank": True,
                         "bank_sscd_copy": b.get("sscd_copy"), "seconds": time.perf_counter() - t0,
                         "worker": worker_id, **versions}, p)
            print(f"  [{key}] prep amg bank (+copy): {len(bank.desc)} images, {time.perf_counter() - t0:.0f}s", flush=True)
        return ensure(f"{key}__prep_amg_bank_copy", p, compute, load_pt)

    def prep_bm_prompts():
        return ensure("bm_prompts", OUT / "bm_prompts.json", sample_bm_prompts, load_json)

    @torch.no_grad()
    def bm_trajectory(x, noise_seed, emb, mitigation=None):   # vg_baselines.bm_trajectory
        gen = torch.Generator("cpu").manual_seed(noise_seed)
        e = eps(x, TIMESTEPS[0], emb)
        trace, log = {n: [] for n in bm.NORMS}, []
        for k, t in enumerate(TIMESTEPS):
            proposal = sched.step(e, t, x, generator=gen).prev_sample
            if k + 1 < len(TIMESTEPS):
                t_next = TIMESTEPS[k + 1]
                e_next = eps(proposal, t_next, emb)
                x0_hat = (proposal - (1 - ABAR[t_next]).sqrt() * e_next) / ABAR[t_next].sqrt()
                coef = float(ABAR[t_next].sqrt())
            else:
                t_next, e_next, x0_hat, coef = None, None, proposal, 1.0
            nrm = bm.norms(x, proposal, x0_hat)
            for n, v in nrm.items():
                trace[n].append(v)
            if mitigation is not None:
                z_d = float(mitigation._z(nrm["delta_norm"], "delta_norm", k)[0])
                z_x0 = float(mitigation._z(nrm["x0_norm"], "x0_norm", k)[0])
                proposal, on = mitigation.step(k, x, proposal, x0_hat, coef)
                if bool(on.any()) and e_next is not None:
                    e_next = eps(proposal, t_next, emb)
                log.append({"step": k, "t": t, "z_delta": z_d, "z_x0": z_x0, "active": bool(on[0]),
                            "kind": int(mitigation.kind[0])})
            x, e = proposal, e_next
        return x, {n: torch.stack(v, 1).cpu() for n, v in trace.items()}, log

    def bm_part(i):
        """Calibration traces of prompts 10i .. 10i+9 (run as a unit: the caller holds its lock)."""
        prompts = prep_bm_prompts()
        if prompts is BLOCKED:
            return BLOCKED
        prompts = prompts["prompts"]
        per = BM_N_PROMPTS // BM_PARTS
        t0, traces, idx = time.perf_counter(), [], list(range(i * per, (i + 1) * per))
        for j in idx:
            c, u = pipe.encode_prompt(prompts[j]["caption"], device, 1, True)
            _, tr, _ = bm_trajectory(init_latent(BM_SEED_BASE + j), BM_SEED_BASE + j, torch.cat([u, c]))
            traces.append(tr)
        atomic_save({"traces": {n: torch.cat([tr[n] for tr in traces]) for n in bm.NORMS}, "prompt_index": idx,
                     "prompts": [prompts[j]["caption"] for j in idx], "seeds": [BM_SEED_BASE + j for j in idx],
                     "sampler": "DDPM fixed_small, 50 steps, CFG 7.5, fp32", "seconds": time.perf_counter() - t0,
                     "worker": worker_id, **versions}, OUT / f"bm_calib_part{i}.pt")
        print(f"  BM calibration part {i}: {time.perf_counter() - t0:.0f}s", flush=True)

    def bm_stats():
        f = OUT / "bm_calibration.pt"
        if f.exists():
            return torch.load(f, weights_only=False)["stats"]
        parts = []
        for i in range(BM_PARTS):
            pf = OUT / f"bm_calib_part{i}.pt"
            r = ensure(f"bm_calib_part{i}", pf, lambda i=i: bm_part(i), load_pt)
            if r is BLOCKED:
                return BLOCKED
            parts.append(r)
        traces = {n: torch.cat([p["traces"][n] for p in parts]) for n in bm.NORMS}   # [50, 50], prompt order
        stats = bm.calibrate(traces, std_floor=BM_STD_FLOOR)
        atomic_save({"stats": stats, "traces": traces, "prompts": sum((p["prompts"] for p in parts), []),
                     "seeds": sum((p["seeds"] for p in parts), []), "std_floor": BM_STD_FLOOR,
                     "parts": [f"bm_calib_part{i}.pt" for i in range(BM_PARTS)],
                     "devices": [p["device"] for p in parts]}, f)   # deterministic merge: concurrent writers agree
        return stats

    # ---- one draw per method
    def run_draw(key, m, n):
        I, c = info[key], ctx(key)
        cs, emb, t0 = I["cs"], c["emb"], time.perf_counter()
        if m == "wen":
            pw = prep_wen(key)
            if pw is BLOCKED:
                return BLOCKED
            z, w = wen.sample(unet, sched, init_latent(cs), pw["e_star"].to(device), c["uncond"],
                              torch.Generator("cpu").manual_seed(n), mitigate=False)
            log = {k: pw[k] for k in ("reached", "n_updates", "loss_before_updates", "final_loss")}
            log["d_per_step"] = w["d"][0].tolist()
            settings = {**pw["settings"], "cfg": wen.CFG, "e_star": "prep_wen.pt (once per prompt)"}
        elif m == "ren":
            L = ren.prompt_length(pipe.tokenizer, I["prompt"])
            with ren.mitigate(unet, L):
                z = sample(init_latent(cs), n, emb)
            log, settings = {"prompt_length": L}, {"C": ren.C, "mask_summary": True, "mask_end": False,
                                                    "mask_uncond": True}
        elif m == "sail":
            ps = prep_sail(key)
            if ps is BLOCKED:
                return BLOCKED
            z = sample(ps["x_sail"].to(device), n, emb)
            log = {k: ps[k] for k in ("accepted", "steps", "loss", "sharp", "prior", "latent_shift")}
            settings = {**ps["settings"], "x_sail": "prep_sail.pt (once per prompt)"}
        elif m == "amg":
            pb = prep_amg(key)
            if pb is BLOCKED:
                return BLOCKED
            if c.get("bank") is None:
                c["bank"] = amg_sd.Bank(pb["desc"].to(device), pb["captions"])
            unet_fn = lambda xb, t, e: unet(xb.to(dt), t, encoder_hidden_states=e).sample   # noqa: E731
            encode_fn = lambda s: pipe.encode_prompt(s, device, 1, False)[0]                # noqa: E731
            z, steps = amg_sd.sample(unet_fn, sched, vae, sscd_model, emb, c["bank"], init_seed=cs, noise_seed=n,
                                     device=device, encode_fn=encode_fn)
            keys = ("step", "t", "sigma", "sim2", "lambda", "on", "dup_on", "sim_on", "nn", "s1", "s2", "c3", "y_N")
            log = {"steps": [{k: s.get(k) for k in keys} for s in steps], "bank_size": len(pb["desc"]),
                   "bank_sscd_copy": pb["bank_sscd_copy"], "n_on": sum(s["on"] for s in steps),
                   "n_dup_on": sum(bool(s.get("dup_on")) for s in steps),
                   "n_sim_on": sum(bool(s.get("sim_on")) for s in steps),
                   "y_N": next((s["y_N"] for s in steps if s["y_N"]), None)}
            settings = {"gating": "code", "c3": "code", "c1": amg_sd.C1, "cfg": amg_sd.CFG_SCALE,
                        "bank": pb["source"], "schedule": (amg_sd.SCHEDULE_A, amg_sd.SCHEDULE_B, amg_sd.SCHEDULE_C)}
        elif m == "bm":
            stats = bm_stats()
            if stats is BLOCKED:
                return BLOCKED
            t0 = time.perf_counter()
            mit = bm.Mitigation(stats, 1, device)
            z, _, steps = bm_trajectory(init_latent(cs), n, emb, mit)
            first = next((s for s in steps if s["kind"]), None)
            log = {"steps": steps, "kind": ["none", "mild", "strong"][int(mit.kind[0])],
                   "first_detection_step": first["step"] if first else None,
                   "n_active": sum(s["active"] for s in steps)}
            settings = {"tau_mild": bm.TAU_MILD, "tau_strong": bm.TAU_STRONG, "gamma": bm.GAMMA,
                        "mild_steps": bm.MILD_STEPS, "threshold_scale": 1.0, "calibration": "bm_calibration.pt"}
        elif m == "geosteer":
            z, steps = sg.geosteer_draw(unet, sched, init_latent(cs), n, emb, GEO_DIR_SEED + n, CFG, dt=dt)
            log = {"steps": steps, "n_active": len(steps)}
            settings = {"a": sg.GEO_A, "rho": sg.GEO_RHO, "K": 1, "h": sg.gs.H, "power_iters": sg.gs.POWER_ITERS,
                        "warm_iters": sg.gs.WARM_ITERS, "jacobian": "d(eps_c - eps_u)/dx", "window": "all 50 steps",
                        "dir_seed": GEO_DIR_SEED + n}
        img = decode(z)
        s = float(feat(img) @ c["ref_feat"])
        atomic_save({"z": z.detach().cpu(), "image": img, "sscd": s, "reference": f"unguided_init{cs}_noise0.pt",
                     "method": m, "log": log, "settings": settings, "prompt_key": key, "prompt": I["prompt"],
                     "init_seed": cs, "noise_seed": n, "unet_dtype": str(dt), "ladder_tag": LADDER_TAG,
                     "seconds": time.perf_counter() - t0, "worker": worker_id, **versions}, out_path(key, m, cs, n))
        print(f"  [{key}] {m} noise {n}: SSCD {s:.3f}, {time.perf_counter() - t0:.0f}s", flush=True)

    # ---- main loop
    us, failed, n_done = units(info), set(), 0
    while True:
        _alive_cache.clear()
        reclaim_stale()
        pending = blocked = 0
        for u in us:
            if time.time() - T0 > HOURS * 3600:
                print(f"time budget hours={HOURS:g} used up; exiting ({n_done} units done here)", flush=True)
                return
            name, out = unit_name(u), unit_output(u, info)
            if out.exists() or name in failed or locked_by_live(name):
                continue
            lk = claim(name)
            if lk is None:
                continue
            try:
                if out.exists():
                    continue
                r = bm_part(u[3]) if u[0] == "bm_part" else run_draw(u[1], u[2], u[3])
                if r is BLOCKED:
                    blocked += 1
                else:
                    n_done += 1
            except Exception:   # noqa: BLE001
                failed.add(name)
                ERRORS.mkdir(parents=True, exist_ok=True)
                (ERRORS / f"{name}.{JOB or HOST}.{PID}.txt").write_text(traceback.format_exc())
                print(f"  FAILED {name}:\n{traceback.format_exc()}", flush=True)
                if len(failed) > 3:
                    sys.exit(f"{len(failed)} failed units in this worker; stopping (see {ERRORS})")
            finally:
                release(lk)
                if device == "cuda":
                    torch.cuda.empty_cache()
        for u in us:
            name = unit_name(u)
            if not unit_output(u, info).exists() and name not in failed and not locked_by_live(name):
                pending += 1
        if pending == 0:
            print(f"no units left for this worker ({n_done} done here, {len(failed)} failed: {sorted(failed)}); "
                  f"{time.time() - T0:.0f}s", flush=True)
            return
        print(f"pass over: {pending} units waiting ({blocked} blocked on preps held by other workers); sleep 60s",
              flush=True)
        time.sleep(60)


def main():
    if CLEAR:
        print(f"reclaimed {reclaim_stale()} stale locks")
        return
    if DRY:
        dry_run()
        return
    info = prompt_info()
    worker(info)


if __name__ == "__main__":
    main()

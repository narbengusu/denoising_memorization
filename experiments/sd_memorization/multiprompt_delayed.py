"""Van Gogh init0 setup (vg_multiseed.py 0.1 fp32 init0) on every prompt that has delayed-CFG atoms.

Per prompt (all keys with m15 delayed-CFG atoms in cache/neighbors_delayed/, AMG first, then mv*):
1. Copy seed: unguided fp32 draws from initial latent s = 0, 1, ..., MAX_SCAN - 1 (step-noise seed 0). Stop at the first
   pair of draws with SSCD >= COPY_SSCD; the copy seed is the earlier one, and its draw is the reference copy (as Van Gogh:
   no training image on disk, reference = the unguided latent-s / noise-0 draw). No pair -> prompt skipped (logged).
2. Atoms: all delayed-CFG chains of the prompt (m15, CFG 0 then 7.5, K = 50 or 20); atoms with SSCD >= COPY_SSCD to the
   reference copy are dropped (as filter_atoms.py, tau 0.5).
3. Draws: latent s, step-noise seeds 0 .. N_DRAWS - 1. Per draw: unguided, FR (uniform prior), Bayesian FR (one
   w ~ Dirichlet(1_K), seed bayesian_fr.prior_seed(noise seed)). Guided: DDPM fixed_small, 50 steps, CFG 7.5, fp32
   UNet, guidance at every step, eta = 0.1 normalized step, temperature max(beta_t, tau) with tau from the q* = 0.99
   cap on the prior-tilted q_max.

Outputs (existing .pt files are reused, so an interrupted run restarts with the same command):
    cache/multiprompt_delayed/<key>/{unguided,fr,bfr}_init<s>_noise<n>.pt
    figures/sd_multiprompt_delayed/<key>.png   rows unguided / FR / BFR, tile label = SSCD to the reference copy
    cache/multiprompt_delayed/summary/<key><tag>.json   per prompt: copy seed, K, SSCD per row and draw (one file per
        prompt, so parallel jobs never write the same file; `select` also reads the older single summary.json)

Selection of the prompts for the full set (fixed before the run, applied to the summaries by `select`):
only draws 0 .. 2 are used. A draw is a copy draw if its unguided SSCD >= COPY_SSCD; a prompt qualifies with >= 2 copy
draws (revised 2026-12-15 from "all 3", after the first 3 prompts, since a visibly ghosted copy can score below 0.5).
Qualifying prompts are ranked on their copy draws only: number of FR + BFR tiles below COPY_SSCD (more first), ties by the
mean FR + BFR SSCD (lower first), then by key. The top N_SELECT = 5 get draws 0 .. 9 (0 .. 2 reused from the cache).
Final set per selected prompt: the first N_FINAL = 5 copy draws in noise-seed order -> figures/.../<key>_memorized5.png.

All randomness is seeded: initial latent seed s (fp16 CPU draw), DDPM step-noise seed n (CPU generator), Dirichlet prior
seed bayesian_fr.prior_seed(n); the atoms are the cached delayed-CFG files. Each .pt records device and library versions.

Usage (from experiments/sd_memorization/):
    python multiprompt_delayed.py                       # all prompts, N_DRAWS = 3
    python multiprompt_delayed.py draws=2 keys=mv01,amg_bloodborne
    python multiprompt_delayed.py select                # print the top 5 and the command for the full set
    python multiprompt_delayed.py draws=10 keys=<the 5 keys from select>
    python multiprompt_delayed.py draws=10 keys=mv19 early=0.15,5   # eta 0.15 on steps 0-4, then 0.1
    python multiprompt_delayed.py draws=10 keys=mv19 eta=0.15       # eta 0.15 at every step
    python multiprompt_delayed.py draws=2 copyatom atoms=filt knn=15 ladder=0.1,3   # eta ladder 0..0.2, start 0.1
On a CUDA GPU the UNet runs fp32 without TF32, gradient
checkpointing or attention slicing; results are close to, not bit-identical with, the MPS runs.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src" / "evaluation"))
from guidance import bayesian_fr, driver  # noqa: E402
import sscd  # noqa: E402
from generate_delayed_neighbors import prompt_and_index  # noqa: E402

MODEL = HERE / "pretrained/stable-diffusion-v1-4"
N_STEPS, CFG, Q_TARGET, ETA = 50, 7.5, 0.99, 0.1
COPY_SSCD = 0.5
MAX_SCAN = 10
ARGS = sys.argv[1:]
N_DRAWS = next((int(a[6:]) for a in ARGS if a.startswith("draws=")), 3)
KEYS = next((a[5:].split(",") for a in ARGS if a.startswith("keys=")), None)
# early=E,M: eta = E for the first M guided steps, ETA after (e.g. early=0.15,5). Guided files, grids and the summary
# entry carry the tag _early<E>x<M>; unguided runs, the copy seed and the atoms are shared with the plain run.
EARLY = next(((float(a[6:].split(",")[0]), int(a[6:].split(",")[1])) for a in ARGS if a.startswith("early=")), None)
# eta=E: eta = E at every step instead of 0.1 (tag _eta<E>); can be combined with early=.
ETA = next((float(a[4:]) for a in ARGS if a.startswith("eta=")), ETA)
# copyatom: the reference copy (unguided latent-s / noise-0 draw) is added once to the atoms (tag _copyatom); atoms with
# SSCD >= COPY_SSCD to it are still dropped, so the copy enters exactly once.
COPY_ATOM = "copyatom" in ARGS
# knn=k: at every step the FR posterior uses only the k atoms nearest to the current denoised estimate y (as basic_fr);
# the prior is renormalized inside that group (tag _knn<k>). fronly: skip the Bayesian FR runs (grid rows unguided / FR).
KNN = next((int(a[4:]) for a in ARGS if a.startswith("knn=")), None)
FR_ONLY = "fronly" in ARGS
# scanonly: stop after step 1 (copy seed); summary cache/multiprompt_delayed/summary/<key>_scan.json. Used to screen new
# prompts for memorization before any atoms exist.
SCAN_ONLY = "scanonly" in ARGS
# atoms=filt|nofilt: real LAION atoms from laion_neighbors.py (cache/neighbors_laion/<key>_<version>.pt) instead of the
# delayed-CFG chains (tag _laion<version>). filt: the SSCD >= COPY_SSCD drop below is applied as usual; nofilt: no drop.
LAION = next((a[6:] for a in ARGS if a.startswith("atoms=")), None)
assert LAION in (None, "filt", "nofilt")
# ladder=D,M: eta moves on the levels LADDER_LEVELS (up to ladder_max), starting at 0.1. At every step, from the denoised estimate y, with
# d_c = |y - copy atom|, d_o = |y - nearest other atom|, L = |copy atom - that atom|: s = (d_c^2 - d_o^2) / L^2
# (-1 at the copy, +1 at the other atom, 0 on the halfway plane). s < -D (still on the copy side) for M steps in a row:
# one level up; s > +D for M steps in a row: one level down; |s| <= D breaks the streak. Needs copyatom. Tag _ladder<D>m<M>;
# the per-step s and eta are stored in the .pt as "ladder_log". Overrides eta= / early=.
LADDER = next(((float(a[7:].split(",")[0]), int(a[7:].split(",")[1])) for a in ARGS if a.startswith("ladder=")), None)
LADDER_LEVELS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
# ladder_start=E / ladder_floor=E: start level (default 0.1) and lowest level (default 0); tag suffix s<E> / f<E> when set.
LADDER_START = LADDER_LEVELS.index(next((float(a[13:]) for a in ARGS if a.startswith("ladder_start=")), 0.1))
LADDER_FLOOR = LADDER_LEVELS.index(next((float(a[13:]) for a in ARGS if a.startswith("ladder_floor=")), 0.0))
# ladder_max=E: highest level (default 0.2, as the first ladder runs; 0.3 allowed); tag suffix x<E> when not 0.2.
LADDER_MAX = LADDER_LEVELS.index(next((float(a[11:]) for a in ARGS if a.startswith("ladder_max=")), 0.2))
# ladma=W: simple ladder (same levels, ladder_start / ladder_floor / ladder_max apply): at every step, the mean of s over
# the last W steps; negative -> one level up, positive -> one level down. Tag _ladma<W> plus the s/f/x suffixes.
LADMA = next((int(a[6:]) for a in ARGS if a.startswith("ladma=")), None)
assert not (LADDER and LADMA)
assert (LADDER is None and LADMA is None) or "copyatom" in ARGS
LAD_SUFFIX = ((f"s{LADDER_LEVELS[LADDER_START]:g}" if LADDER_START != 2 else "")
              + (f"f{LADDER_LEVELS[LADDER_FLOOR]:g}" if LADDER_FLOOR != 0 else "")
              + (f"x{LADDER_LEVELS[LADDER_MAX]:g}" if LADDER_MAX != 4 else ""))
TAG = ((f"_eta{ETA:g}" if ETA != 0.1 else "") + (f"_early{EARLY[0]:g}x{EARLY[1]}" if EARLY else "")
       + (f"_ladder{LADDER[0]:g}m{LADDER[1]}" + LAD_SUFFIX if LADDER else "")
       + (f"_ladma{LADMA}" + LAD_SUFFIX if LADMA else "")
       + ("_copyatom" if COPY_ATOM else "") + (f"_knn{KNN}" if KNN else "") + (f"_laion{LAION}" if LAION else ""))
ATOM_DIR = HERE / "cache/neighbors_delayed"
OUT = HERE / "cache/multiprompt_delayed"
FIG = HERE / "figures/sd_multiprompt_delayed"


def load_summary():
    old = OUT / "summary.json"
    summary = json.loads(old.read_text()) if old.exists() else {}
    for f in sorted((OUT / "summary").glob("*.json")):
        summary[f.stem] = json.loads(f.read_text())
    return summary


def write_summary(name, entry):
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    (OUT / "summary" / f"{name}.json").write_text(json.dumps(entry, indent=1))


def font(size):   # Helvetica on macOS, DejaVu on Linux, else PIL's built-in font
    for f in ("/System/Library/Fonts/Helvetica.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def eta_at(k):   # step index k = 0 .. N_STEPS - 1
    return EARLY[0] if EARLY and k < EARLY[1] else ETA


def atom_files(key):
    if LAION:
        return [HERE / f"cache/neighbors_laion/{key}_{LAION}.pt"]
    return sorted(ATOM_DIR.glob(f"{key}_idx*_m15_early0_cfg7.5_aux12345_k*.pt"))


def all_keys():
    keys = sorted({f.name.split("_idx")[0] for f in ATOM_DIR.glob("*_m15_early0_cfg7.5_aux12345_k*.pt")})
    return [k for k in keys if k.startswith("amg")] + [k for k in keys if not k.startswith("amg")]


N_SELECT, N_SCREEN, N_FINAL = 5, 3, 5


def select():
    summary = load_summary()
    ranked = []
    for key, r in summary.items():
        sc = r.get("sscd")
        if not sc or "_eta" in key or "_early" in key:   # selection uses the plain-eta runs only
            continue
        copy = [j for j, v in enumerate(sc["unguided"][:N_SCREEN]) if v >= COPY_SSCD]
        if len(copy) < 2:
            continue
        guided = [sc[m][j] for m in ("fr", "bfr") for j in copy]
        ranked.append((-sum(v < COPY_SSCD for v in guided), float(np.mean(guided)), key))
    ranked.sort()
    for neg, mean, key in ranked:
        print(f"{key}: {-neg} escaped tiles, mean guided SSCD {mean:.3f}, unguided {summary[key]['sscd']['unguided'][:N_SCREEN]}")
    top = [k for _, _, k in ranked[:N_SELECT]]
    print(f"python multiprompt_delayed.py draws=10 keys={','.join(top)}")


def main():
    import diffusers
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from diffusers.utils.torch_utils import randn_tensor

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda":   # exact fp32 matmuls/convolutions (no TF32), as on MPS
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dt = torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dt, safety_checker=None,
                                                   requires_safety_checker=False).to(device)
    unet, vae = pipe.unet, pipe.vae
    unet.requires_grad_(False)
    if device != "cuda":   # fp32 backward through the UNet: fits in Mac memory (exact, slower); not needed on an H100
        unet.enable_gradient_checkpointing()
        pipe.enable_attention_slicing()
    sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler", variance_type="fixed_small", clip_sample=False)
    sched.set_timesteps(N_STEPS)
    TIMESTEPS = [int(t) for t in sched.timesteps]
    ABAR = sched.alphas_cumprod.to(device)
    sscd_model = sscd.load_model(device)
    state = {}

    def eps(x, t):
        e_u, e_c = unet(torch.cat([x, x]).to(dt), t, encoder_hidden_states=state["emb"]).sample.float().chunk(2)
        return e_u + CFG * (e_c - e_u)

    @torch.no_grad()
    def tau_for_tilted_qmax(sq_d, log_prior, q_target, iters=60):   # as vg_multiseed / notebook 05
        E = 0.5 * sq_d
        E = E - E.min(-1, keepdim=True).values
        scale = E.median(-1).values.clamp(min=1e-12)
        lo, hi = torch.log(scale * 1e-8), torch.log(scale * 1e8)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            qm = torch.softmax(log_prior - E / mid.exp()[:, None], dim=-1).max(-1).values
            too_sharp = qm > q_target
            lo = torch.where(too_sharp, mid, lo)
            hi = torch.where(too_sharp, hi, mid)
        return hi.exp()

    def fr_energy_tilted(y, ref, log_prior, t):   # as vg_multiseed / notebook 05
        if KNN and ref.shape[0] > KNN:   # the KNN atoms nearest to y; prior renormalized inside the group
            with torch.no_grad():
                idx = ((y.detach()[:, None] - ref[None]) ** 2).sum(-1).topk(KNN, dim=-1, largest=False).indices
            g = y[:, None] - ref[idx]
            lp = torch.log_softmax(log_prior[idx], dim=-1)
        else:
            g = y[:, None] - ref[None]
            lp = log_prior[None]
        beta_t = (1 - ABAR[t]).expand(1)
        with torch.no_grad():
            tau = tau_for_tilted_qmax((g.detach() ** 2).sum(-1), lp, Q_TARGET)
        temp = torch.maximum(beta_t, tau.to(beta_t))[:, None]
        q = torch.softmax(lp - 0.5 * (g ** 2).sum(-1) / temp, dim=-1)
        Eg = (q[..., None] * g).sum(1)
        Eg2 = (q * (g ** 2).sum(-1)).sum(1)
        return (Eg2 - (Eg ** 2).sum(-1)) / beta_t ** 2

    def sample(init_seed, noise_seed, ref=None, log_prior=None):
        """DDPM from the fp16 initial latent of init_seed (as vg_multiseed); FR-guided at every step if ref is given."""
        x = randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(init_seed),
                         device=torch.device(device), dtype=torch.float16).float()
        gen = torch.Generator("cpu").manual_seed(noise_seed)
        sample.bad_steps = []
        sample.ladder_log = [] if (LADDER or LADMA) and ref is not None else None
        level, streak, last_call, s_hist = LADDER_START, 0, 0, []
        for k, t in enumerate(TIMESTEPS):
            if ref is not None:
                x_in = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    e = eps(x_in, t)
                    y = ((x_in - (1 - ABAR[t]).sqrt() * e) / ABAR[t].sqrt()).flatten(1)
                    (grad,) = torch.autograd.grad(fr_energy_tilted(y, ref, log_prior, t).sum(), x_in)
                if not torch.isfinite(grad).all():
                    sample.bad_steps.append(k)
                eta_k = eta_at(k)
                if LADDER or LADMA:   # the copy atom is the last row of ref (copyatom)
                    with torch.no_grad():
                        yd = y.detach()[0]
                        d2 = ((ref - yd) ** 2).sum(-1)
                        o = int(d2[:-1].argmin())
                        s = float((d2[-1] - d2[o]) / ((ref[-1] - ref[o]) ** 2).sum().clamp(min=1e-12))
                    if LADMA:   # mean of s over the last LADMA steps: below 0 up, above 0 down
                        s_hist.append(s)
                        m = sum(s_hist[-LADMA:]) / len(s_hist[-LADMA:])
                        level = min(max(level + (1 if m < 0 else -1 if m > 0 else 0), LADDER_FLOOR), LADDER_MAX)
                    else:
                        call = -1 if s < -LADDER[0] else 1 if s > LADDER[0] else 0   # -1 copy side, +1 other side
                        streak = streak + 1 if call != 0 and call == last_call else (1 if call != 0 else 0)
                        last_call = call
                        if streak >= LADDER[1]:
                            level = min(max(level - call, LADDER_FLOOR), LADDER_MAX)
                            streak = 0
                    eta_k = LADDER_LEVELS[level]
                    sample.ladder_log.append((k, round(s, 4), o, eta_k))
                with torch.no_grad():
                    x_next = sched.step(e.detach(), t, x, generator=gen).prev_sample
                    x_next = x_next + driver.guidance_correction(grad.flatten(1), x.flatten(1), x_next.flatten(1),
                                                                 eta_k, t).view_as(x_next)
            else:
                with torch.no_grad():
                    x_next = sched.step(eps(x, t), t, x, generator=gen).prev_sample
            x = x_next.detach()
            if ref is not None and device == "mps":
                torch.mps.empty_cache()
        return x

    @torch.no_grad()
    def decode(z):
        x = ((vae.decode(z.to(device).float() / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        return (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    def feat(img):
        return sscd.descriptors(sscd_model, [img], device, 1).float()[0]

    def run(key, name, s, n, **kw):
        f = OUT / key / f"{name}_init{s}_noise{n}{TAG if name != 'unguided' else ''}.pt"
        if f.exists():
            return torch.load(f, weights_only=False)["z"]
        t0 = time.perf_counter()
        z = sample(s, n, **kw).cpu()
        torch.save({"z": z, "prompt_key": key, "prompt": state["prompt"], "init_seed": s, "noise_seed": n, "eta": ETA,
                    "eta_early": list(EARLY) if EARLY and name != "unguided" else None,
                    "q_target": Q_TARGET, "renorm": False, "unet_dtype": str(dt), "run": name,
                    "nonfinite_grad_steps": sample.bad_steps, "ladder": list(LADDER or ["ma", LADMA]) + [LADDER_LEVELS[LADDER_START], LADDER_LEVELS[LADDER_FLOOR], LADDER_LEVELS[LADDER_MAX]] if (LADDER or LADMA) and name != "unguided" else None,
                    "ladder_log": getattr(sample, "ladder_log", None) if name != "unguided" else None, "device": device, "torch": str(torch.__version__),
                    "diffusers": diffusers.__version__, "prior_seed": bayesian_fr.prior_seed(n) if name == "bfr" else None,
                    "atom_files": [p.name for p in atom_files(key)], "atoms_kept": state.get("keep")}, f)
        print(f"  [{key}] {name} init {s} noise {n}: {time.perf_counter() - t0:.0f}s"
              + (f", non-finite gradient at steps {sample.bad_steps}" if sample.bad_steps else ""), flush=True)
        return z

    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    big, small = font(14), font(12)

    keys = KEYS or all_keys()
    print(f"{len(keys)} prompts, {N_DRAWS} draws each: {keys}", flush=True)
    for key in keys:
        t_key = time.perf_counter()
        prompt, _ = prompt_and_index(key)
        state["prompt"] = prompt
        cond, uncond = pipe.encode_prompt(prompt, device, 1, True)
        state["emb"] = torch.cat([uncond, cond])
        (OUT / key).mkdir(parents=True, exist_ok=True)
        state["keep"] = None   # unguided runs before the atom filter
        print(f"[{key}] {prompt!r}", flush=True)

        # 1. copy seed
        feats, copy_seed = [], None
        for s in range(MAX_SCAN):
            fs = feat(decode(run(key, "unguided", s, 0)))
            sims = [float(fs @ f) for f in feats]
            print(f"  [{key}] scan latent {s}: SSCD to earlier draws " + " ".join(f"{v:.2f}" for v in sims), flush=True)
            hit = [j for j, v in enumerate(sims) if v >= COPY_SSCD]
            feats.append(fs)
            if hit:
                copy_seed = hit[0]
                break
        if copy_seed is None:
            print(f"[{key}] no copy pair in {MAX_SCAN} latents, skipped", flush=True)
            write_summary(key + ("_scan" if SCAN_ONLY else TAG), {"prompt": prompt, "copy_seed": None, "scanned": MAX_SCAN})
            continue
        ref_feat = feats[copy_seed]
        print(f"  [{key}] copy seed {copy_seed}", flush=True)
        if SCAN_ONLY:
            write_summary(key + "_scan", {"prompt": prompt, "copy_seed": copy_seed, "scanned": len(feats)})
            continue

        # 2. atoms
        saved = [torch.load(f) for f in atom_files(key)]
        assert all(d["prompt"] == prompt for d in saved)
        U = torch.cat([d["U"] for d in saved]).float()
        atom_sscd = [float(feat(decode(u[None])) @ ref_feat) for u in U]
        keep = [k for k, v in enumerate(atom_sscd) if v < COPY_SSCD or LAION == "nofilt"]
        state["keep"] = keep
        K = len(keep)
        print(f"  [{key}] atoms: {len(U)} {'LAION ' + LAION if LAION else 'delayed-CFG chains'}, {len(U) - K} dropped as copies, K = {K}", flush=True)
        ref = U[keep].flatten(1).to(device)
        if COPY_ATOM:
            z_copy = run(key, "unguided", copy_seed, 0)
            ref = torch.cat([ref, z_copy.flatten(1).float().to(device)])
            K += 1
            print(f"  [{key}] reference copy added as atom, K = {K}", flush=True)

        # 3. draws
        uniform = torch.full((K,), -float(np.log(K)), device=device)
        for n in range(N_DRAWS):
            run(key, "unguided", copy_seed, n)
            w = bayesian_fr.dirichlet_weights(K, bayesian_fr.prior_seed(n))
            dirichlet = torch.log(w.float().clamp_min(1e-12)).to(device)
            run(key, "fr", copy_seed, n, ref=ref, log_prior=uniform)
            if not FR_ONLY:
                run(key, "bfr", copy_seed, n, ref=ref, log_prior=dirichlet)
            if device == "mps":
                torch.mps.empty_cache()

        # grids + summary
        rows = [("unguided", "Unguided"), ("fr", "FR")] + ([] if FR_ONLY else [("bfr", "Bayesian FR")])
        tiles = {(name, j): decode(torch.load(OUT / key / f"{name}_init{copy_seed}_noise{j}{TAG if name != 'unguided' else ''}.pt", weights_only=False)["z"])
                 for name, _ in rows for j in range(N_DRAWS)}
        scores = {name: [round(float(feat(tiles[name, j]) @ ref_feat), 3) for j in range(N_DRAWS)] for name, _ in rows}

        def grid(draws, out):
            S, LW = 160, 110
            canvas = Image.new("RGB", (LW + len(draws) * S, len(rows) * S + 40), "white")
            dr = ImageDraw.Draw(canvas)
            dr.text((6, 3), f"{key}: {prompt[:90]}   (copy seed {copy_seed}, K = {K})", fill="black", font=small)
            for c, j in enumerate(draws):
                dr.text((LW + c * S + 4, 22), f"noise {j}", fill="black", font=small)
            for r, (name, lab) in enumerate(rows):
                dr.text((6, 40 + r * S + S // 2 - 8), lab, fill="black", font=big)
                for c, j in enumerate(draws):
                    v = scores[name][j]
                    x0, y0 = LW + c * S, 40 + r * S
                    canvas.paste(Image.fromarray(tiles[name, j]).resize((S, S), Image.LANCZOS), (x0, y0))
                    dr.rectangle([x0 + S - 38, y0 + S - 18, x0 + S, y0 + S], fill="black")
                    dr.text((x0 + S - 34, y0 + S - 16), f"{v:.2f}", fill="#ff6b6b" if v >= COPY_SSCD else "white", font=small)
            canvas.save(out)

        grid(range(N_DRAWS), FIG / f"{key}{TAG}.png")
        memorized = [j for j in range(N_DRAWS) if scores["unguided"][j] >= COPY_SSCD][:N_FINAL]
        if N_DRAWS > N_SCREEN and len(memorized) == N_FINAL:
            grid(memorized, FIG / f"{key}{TAG}_memorized{N_FINAL}.png")
        write_summary(key + TAG, {"prompt": prompt, "copy_seed": copy_seed, "eta": ETA, "eta_early": EARLY, "ladder": list(LADDER or ["ma", LADMA]) + [LADDER_LEVELS[LADDER_START], LADDER_LEVELS[LADDER_FLOOR], LADDER_LEVELS[LADDER_MAX]] if (LADDER or LADMA) else None, "K": K, "n_atoms": len(U),
                        "atom_sscd": [round(v, 3) for v in atom_sscd], "sscd": scores, "memorized_draws": memorized})
        print(f"[{key}] done in {(time.perf_counter() - t_key) / 60:.0f} min: "
              + "  ".join(f"{lab} " + " ".join(f"{v:.2f}" for v in scores[name]) for name, lab in rows), flush=True)


if __name__ == "__main__":
    select() if "select" in ARGS else main()

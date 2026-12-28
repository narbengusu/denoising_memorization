"""Neighbors (atoms) for memorized SD v1-4 prompts via delayed CFG.

Each neighbor is one DDPM chain (`fixed_small`, 50 steps) started from fresh noise, with guidance scale EARLY_CFG for the first
DELAY_STEPS steps and CFG for the rest. Same sampler as `delayed_cfg` in 04_neighbors_all_prompts.ipynb (section 1d).

Prompts: 20 exact-copy ("MV", Webster 2023) prompts from data/sdv1_500_memorized.jsonl, given by LAION index; the caption is read
from the jsonl, so it is the exact training caption.

Seeds: each prompt has its own base seed b = AUX_SEED + LAION index, so the chains of different prompts start from different
noise (with one shared seed set, chain k gets the same layout for every prompt, since the first DELAY_STEPS steps barely see the
prompt). Chain k (k = 0, 1, 2, ...) uses initial latent seed b + START_NOISE_OFFSET + k and step noise seed b + k. Chains are independent, so chains 10-19 can be generated later and concatenated with chains 0-9.

Output: one file per prompt and chain range,
    cache/neighbors_delayed/<key>_idx<LAION index>_m<DELAY_STEPS>_early<EARLY_CFG>_cfg<CFG>_aux<AUX_SEED>_k<first>-<last>.pt
with the latents U [K, 4, 64, 64] (fp32) and all settings, plus a decoded preview grid with the same name (.png).
--init-seed S: every chain starts from the initial latent of seed S (the copy's seed), chains differ only in step noise;
the file name gets _init<S>. Existing files are skipped, so an interrupted run can be restarted with the same command.

Usage (from experiments/sd_memorization/):
    python generate_delayed_neighbors.py --chains 0 10      # chains 0-9
    python generate_delayed_neighbors.py --chains 10 20     # chains 10-19
    python generate_delayed_neighbors.py --chains 0 1 --keys mv01   # quick check
    python generate_delayed_neighbors.py --chains 0 3 --keys mv01 --delay 5 --early-cfg 7.5 --cfg 0   # early CFG, then unconditional
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL = HERE / "pretrained/stable-diffusion-v1-4"
PROMPT_FILE = HERE / "data/sdv1_500_memorized.jsonl"
OUT_DIR = HERE / "cache/neighbors_delayed"

N_STEPS = 50
CFG = 7.5
DELAY_STEPS = 15
EARLY_CFG = 0.0
AUX_SEED = 12345
START_NOISE_OFFSET = 1_000_000   # same offset as notebook 04

# key -> LAION index (Webster 2023 label "MV")
PROMPTS = {
    "mv09": 1414204477,   # Renegade RSS Laptop Backpack - View 10
    "mv19": 530890567,    # If Barbie Were The Face of The World's Most Famous Paintings
    # candidates (2026-12-18), Webster list, artwork / game / design captions; screened for copies before use
    "wb_vg_skull": 1503706021,         # Skull of a Skeleton with Burning Cigarette by Vincent van Gogh Throw Pillow
    "wb_morris_tulips": 1279831441,    # Vintage Tulips by William Morris Throw Pillow
    "wb_dore_rose": 1393575594,        # Gustave Dore The White Rose iPhone case (blue) iPhone 5 Cases
    "wb_got_pinup": 2133049446,        # Artist's Series Depicts <i>Game of Thrones</i> Characters Drawn as Pin-Up Girls
    "wb_south_park": 603108831,        # <em>South Park: The Stick of Truth</em> Review (Multi-Platform)
    "wb_dreamfall": 1495193291,        # <i>Dreamfall Chapters: The Longest Journey</i> Will Be A PlayStation 4 Exclusive
    "wb_fez": 221118480,               # <i>Fez</i> Creator Phil Fish and Polytron Corporation Hacked, Doxxed
    "wb_musicians_games": 1975651677,  # 33 Screenshots of Musicians in Videogames
    "wb_daft_punk": 462118410,         # "Daft Punk, Jay Z Collaborate on ""Computerized"""
    "wb_dead_weather": 723561227,      # "Listen to The Dead Weather's New Song, ""Buzzkill(er)"""
    "wb_passion_pit": 567947515,       # "Watch: Passion Pit's New Video, ""Lifted Up (1985)"""
    "wb_sugar_skull": 1144687178,      # Signature Purple Ombre Sugar Skull and Rose Bedding
    "wb_blue_fractal": 1187484058,     # Designart Blue Fractal Abstract Illustration Abstract Canvas Wall Art - 7 Panels
    "wb_eiffel_red": 781859091,        # Design Art Beautiful View of Paris Paris Eiffel Towerunder Red Sky ...
    "wb_fall_forest": 1208775630,      # Design Art Light in Dense Fall Forest with Fog Ultra Vibrant Landscape ...
}

# key -> prompt, as printed in AMG (Chen et al., CVPR 2024), appendix Figs. 13-15 ("Prompt:" rows). Not in the jsonl except
# long_dark (same string as the LAION caption). Index: the LAION index where the prompt is the LAION caption, else
# crc32(prompt), so each prompt still has its own base seed AUX_SEED + index.
AMG_PROMPTS = {
    "amg_van_gogh":   "VAN GOGH CAFE TERASSE copy.jpg",
    "amg_long_dark":  "<i>The Long Dark</i> Gets First Trailer, Steam Early Access",
    "amg_ann_graham": "Ann Graham Lotz",
    "amg_captain_marvel": "Captain Marvel Exclusive Ccxp Poster Released Online By Marvel",
}
AMG_LAION_INDEX = {"amg_long_dark": 1181537244}


def prompt_and_index(key):
    """(prompt, index) for a PROMPTS key (caption read from PROMPT_FILE) or an AMG_PROMPTS key."""
    import zlib
    if key in AMG_PROMPTS:
        prompt = AMG_PROMPTS[key]
        return prompt, AMG_LAION_INDEX.get(key, zlib.crc32(prompt.encode()))
    idx = PROMPTS[key]
    for line in PROMPT_FILE.read_text().splitlines():
        r = json.loads(line)
        if r["index"] == idx:
            return r["caption"], idx
    raise KeyError(f"LAION index {idx} not in {PROMPT_FILE}")


def main():
    global DELAY_STEPS, EARLY_CFG, CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, nargs=2, metavar=("FIRST", "STOP"), required=True, help="chains FIRST, ..., STOP - 1")
    ap.add_argument("--delay", type=int, default=DELAY_STEPS, help="number of first steps run at --early-cfg")
    ap.add_argument("--early-cfg", type=float, default=EARLY_CFG, help="guidance scale of the first --delay steps")
    ap.add_argument("--cfg", type=float, default=CFG, help="guidance scale of the remaining steps")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="every chain starts from this initial latent (e.g. the copy's seed); chains differ only in step noise")
    ap.add_argument("--keys", nargs="*", default=None, help="PROMPTS or AMG_PROMPTS keys (default: all PROMPTS); 'amg' = all AMG_PROMPTS")
    args = ap.parse_args()
    DELAY_STEPS, EARLY_CFG, CFG = args.delay, args.early_cfg, args.cfg
    first, stop = args.chains
    init_seed = args.init_seed
    keys = args.keys or list(PROMPTS)
    if keys == ["amg"]:
        keys = list(AMG_PROMPTS)

    import diffusers
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from diffusers.utils.torch_utils import randn_tensor
    from PIL import Image

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if device != "cpu" else torch.float32   # UNet / text encoder; VAE stays fp32

    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dt, safety_checker=None,
                                                   requires_safety_checker=False).to(device)
    pipe.vae.to(torch.float32)
    unet, vae = pipe.unet, pipe.vae
    sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler", variance_type="fixed_small", clip_sample=False)
    sched.set_timesteps(N_STEPS)
    timesteps = [int(t) for t in sched.timesteps]

    @torch.no_grad()
    def eps(x, t, emb, w):
        e_u, e_c = unet(torch.cat([x, x]).to(dt), t, encoder_hidden_states=emb).sample.float().chunk(2)
        return e_u + w * (e_c - e_u)

    @torch.no_grad()
    def chain(k, emb, base):
        z = randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(
                             init_seed if init_seed is not None else base + START_NOISE_OFFSET + k),
                         device=torch.device(device), dtype=torch.float32)
        gen = torch.Generator("cpu").manual_seed(base + k)
        for n, s in enumerate(timesteps):
            z = sched.step(eps(z, s, emb, EARLY_CFG if n < DELAY_STEPS else CFG), s, z, generator=gen).prev_sample
        return z

    @torch.no_grad()
    def decode(z):
        x = torch.cat([(vae.decode(zi[None] / vae.config.scaling_factor).sample + 1) / 2 for zi in z]).clamp(0, 1)
        return (x.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, chains {first}-{stop - 1}, {len(keys)} prompts -> {OUT_DIR.relative_to(HERE)}", flush=True)
    for key in keys:
        prompt, idx = prompt_and_index(key)
        base = AUX_SEED + idx   # per-prompt base seed
        stem = f"{key}_idx{idx}_m{DELAY_STEPS}_early{EARLY_CFG:g}_cfg{CFG:g}_aux{AUX_SEED}{f'_init{init_seed}' if init_seed is not None else ''}_k{first:03d}-{stop - 1:03d}"
        path = OUT_DIR / f"{stem}.pt"
        if path.exists():
            print(f"[{key}] {path.name} exists, skipped", flush=True)
            continue
        cond, uncond = pipe.encode_prompt(prompt, device, 1, True)
        emb = torch.cat([uncond, cond])
        t0 = time.perf_counter()
        U = torch.cat([chain(k, emb, base) for k in range(first, stop)])
        torch.save({"method": "delayed", "U": U.cpu(), "prompt": prompt, "prompt_key": key, "laion_index": idx,
                    "chains": list(range(first, stop)), "chain_seeds": [base + k for k in range(first, stop)],
                    "start_noise_seeds": [init_seed if init_seed is not None else base + START_NOISE_OFFSET + k for k in range(first, stop)],
                    "init_seed": init_seed,
                    "aux_seed": AUX_SEED, "base_seed": base, "start_noise_offset": START_NOISE_OFFSET, "delay_steps": DELAY_STEPS, "early_cfg": EARLY_CFG, "cfg": CFG, "n_steps": N_STEPS,
                    "scheduler": "DDPM fixed_small, clip_sample=False", "model": "stable-diffusion-v1-4",
                    "device": device, "unet_dtype": str(dt), "torch": str(torch.__version__), "diffusers": diffusers.__version__}, path)
        imgs = decode(U)
        h, w = imgs.shape[1] // 4, imgs.shape[2] // 4
        small = [np.asarray(Image.fromarray(im).resize((w, h), Image.LANCZOS)) for im in imgs]
        Image.fromarray(np.concatenate(small, axis=1)).save(OUT_DIR / f"{stem}.png")
        print(f"[{key}] {len(U)} neighbors -> {path.name}: {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

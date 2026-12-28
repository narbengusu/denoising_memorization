"""Paper figure: noising a CelebA-HQ training image, and the denoising trajectory that regenerates it.

Columns share one noise level sigma, clean on the left, pure noise on the right:
  Forward   x_sigma = x_0 + sigma * eps for the training latent x_0 and one fixed eps (read left to right)
  Backward  the unguided 32-step Heun trajectory of SEED, from its own starting noise (read right to left)
  FR        with --fr: the same starting noise with FR (reported settings: q* = 0.99)
The training image is not chosen by hand: it is the nearest of the 200 fine-tuning latents to the backward row's final
sample, and the script stops if that sample is not a copy (d1/d2 >= 1/3).

Noise is added in the SD-VAE latent space. Every tile is a decoded latent, rescaled by sigma_data / sqrt(sigma^2 +
sigma_data^2) before decoding so that its size matches clean latents; the forward sigma = 0 tile is the VAE
reconstruction of the training image.

Writes figures/celeba_hq_noising_denoising.pdf (with --fr: celeba_hq_noising_denoising_fr.pdf).

    .venv/bin/python experiments/celeba_hq/noising_denoising_figure.py [--seed 10595] [--fr]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models import celeba_hq_edm as E  # noqa: E402
from plotting import wsstyle  # noqa: E402

SEED = 10595                              # first memorized showcase seed of benchmark.ipynb
FORWARD_NOISE_SEED = 0                    # eps of the forward row, unrelated to the backward row's starting noise
STEPS = [32, 22, 20, 19, 18, 16, 13, 0]   # sampler grid indices shown, clean (sigma = 0) to noise (sigma = 80)


def trajectory(sampler):
    """States of one sampler run at sigmas[0..N_STEPS]. Each state is the input of the next Heun step, so FR's pushes
    are included; the last one is the returned sample."""
    states, heun_step = [], E.heun_step

    def recording_step(m, x, step, *args, **kwargs):
        assert step == len(states), (step, len(states))
        states.append(x.detach().clone())
        return heun_step(m, x, step, *args, **kwargs)

    E.heun_step = recording_step
    try:
        z = sampler()["z"]
    finally:
        E.heun_step = heun_step
    assert len(states) == E.N_STEPS, len(states)
    return states + [z.to(states[0].device)]


def tile(m, x, step):
    """State at sigmas[step] -> uint8 [H, W, 3]."""
    sigma, sd = float(m["sigmas"][step]), float(m["sigma_data"])
    return E.decode(m, x * sd / (sigma ** 2 + sd ** 2) ** 0.5).permute(1, 2, 0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fr", action="store_true", help="add the FR row")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    m = E.load(device)

    backward = trajectory(lambda: E.unguided(m, args.seed))
    match = E.memorization(m, backward[-1])
    print(f"seed {args.seed} unguided: {match}")
    if not match["is_memorized"]:
        sys.exit("The unguided sample is not a copy of a training image; choose another --seed.")

    x0 = m["X_train"][match["nn_idx"]].unsqueeze(0)
    eps = torch.randn(x0.shape, generator=torch.Generator("cpu").manual_seed(FORWARD_NOISE_SEED)).to(x0)
    rows = {"Forward": [x0 + sigma * eps for sigma in m["sigmas"]], "Backward": backward}
    if args.fr:
        rows["FR"] = trajectory(lambda: E.fr(m, args.seed))
        print(f"seed {args.seed} FR: {E.memorization(m, rows['FR'][-1])}")

    wsstyle.paper_style()
    n_rows, n_cols = len(rows), len(STEPS)
    width, left, right, top, bottom, gap = wsstyle.FULL_WIDTH, 1.2, 0.04, 0.35, 0.04, 0.06
    row_gap = 0.32                        # room for the arrow above each row but the first
    size = (width - left - right - (n_cols - 1) * gap) / n_cols
    top += row_gap                        # and above the first, under the sigma labels
    height = top + bottom + n_rows * size + (n_rows - 1) * row_gap
    fig = plt.figure(figsize=(width, height))
    for r, (label, states) in enumerate(rows.items()):
        y = height - top - (r + 1) * size - r * row_gap
        fig.text((left - 0.15) / width, (y + size / 2) / height, label, ha="right", va="center")
        for c, step in enumerate(STEPS):
            x = left + c * (size + gap)
            ax = fig.add_axes([x / width, y / height, size / width, size / height])
            ax.imshow(tile(m, states[step], step))
            wsstyle.strip_axes(ax)
            if r == 0:
                fig.text((x + size / 2) / width, (height - 0.05) / height, rf"$\sigma = {float(m['sigmas'][step]):.2g}$",
                         ha="center", va="top")
        ends = [left / width, (width - right) / width]
        start, stop = ends if label == "Forward" else ends[::-1]
        arrow_y = (y + size + row_gap / 2) / height
        fig.add_artist(FancyArrowPatch((start, arrow_y), (stop, arrow_y), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=14, color=wsstyle.C["muted"], lw=1.4, shrinkA=0, shrinkB=0))
    print(wsstyle.save(fig, "celeba_hq_noising_denoising" + ("_fr" if args.fr else "")))


if __name__ == "__main__":
    main()

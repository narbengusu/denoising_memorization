"""Paper figure: Stable Diffusion v1-4, Van Gogh prompt, unguided vs. FR vs. Bayesian FR over 10 draws.

Draws: the runs of the multi-prompt table (baselines_multiprompt_report.py), key amg_van_gogh: initial latent = copy seed of
the summary (0), step-noise seeds 0-9, adaptive eta ladder (start 0.15, floor 0.05, max 0.3), k = 15 nearest atoms, LAION
atoms plus the reference copy (LADDER_TAG), read from cache/multiprompt_delayed. Each image has its SSCD score below
(cosine to the memorized image, the unguided noise-0 draw = draw 1), in vermilion from the copy threshold 0.5 on, as
the CIFAR-10 / CelebA-HQ methods figures (src/evaluation/benchmark.methods_figure).

Writes figures/sd_van_gogh_fr_bfr_ladder.pdf (repo root, wsstyle.save); prints the scores next to the summary's.
Usage (from experiments/sd_memorization/):
    python vg_paper_figure.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src" / "evaluation"))
import sscd  # noqa: E402
from baselines_multiprompt import LADDER_TAG  # noqa: E402
from plotting import wsstyle  # noqa: E402

KEY = "amg_van_gogh"
MPD = HERE / "cache/multiprompt_delayed"
SUMMARY = json.loads((MPD / "summary" / f"{KEY}{LADDER_TAG}.json").read_text())
D, CS = MPD / KEY, SUMMARY["copy_seed"]
REF_COPY = D / f"unguided_init{CS}_noise0.pt"
ROWS = {"Unguided": f"unguided_init{CS}_noise{{n}}.pt",
        "FR": f"fr_init{CS}_noise{{n}}{LADDER_TAG}.pt",
        "Bayesian FR": f"bfr_init{CS}_noise{{n}}{LADDER_TAG}.pt"}
DRAWS = range(10)
THRESHOLD = 0.5
RES = 256   # pixels per tile in the PDF
COPY_COLOR = wsstyle.OKABE_ITO["vermilion"]


def main():
    from diffusers import AutoencoderKL
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    vae = AutoencoderKL.from_pretrained(HERE / "pretrained/stable-diffusion-v1-4", subfolder="vae").to(dev).eval()
    model = sscd.load_model(dev)

    @torch.no_grad()
    def decode(z):
        x = ((vae.decode(z.to(dev).float() / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        return (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    ref = sscd.descriptors(model, [decode(torch.load(REF_COPY)["z"])], dev, 1).float()[0]
    images, scores = {}, {}
    for lab, pattern in ROWS.items():
        for n in DRAWS:
            img = decode(torch.load(D / pattern.format(n=n))["z"])
            scores[lab, n] = float(sscd.descriptors(model, [img], dev, 1).float()[0] @ ref)
            images[lab, n] = np.asarray(Image.fromarray(img).resize((RES, RES), Image.LANCZOS))

    wsstyle.paper_style()
    n_rows, n_cols = len(ROWS), len(DRAWS)
    width, left, right, top, bottom = wsstyle.FULL_WIDTH, 1.25, 0.04, 0.32, 0.04
    gap, row_gap = 0.05, 0.30   # row_gap leaves room for the score
    tile = (width - left - right - (n_cols - 1) * gap) / n_cols
    height = top + bottom + n_rows * tile + n_rows * row_gap
    fig = plt.figure(figsize=(width, height))
    for i, lab in enumerate(ROWS):
        y = top + i * (tile + row_gap)
        for j, n in enumerate(DRAWS):
            x = left + j * (tile + gap)
            ax = fig.add_axes([x / width, 1 - (y + tile) / height, tile / width, tile / height])
            ax.imshow(images[lab, n], interpolation="none")   # embed at RES px (no resampling to savefig.dpi)
            wsstyle.strip_axes(ax)
            v = scores[lab, n]
            ax.set_xlabel(f"SSCD {v:.2f}", fontsize=wsstyle.FONT_SIZE - 1, labelpad=3,
                          color=COPY_COLOR if v >= THRESHOLD else "black")
            if i == 0:
                ax.set_title(f"draw {j + 1}", fontsize=wsstyle.FONT_SIZE, pad=4)
            if j == 0:
                ax.set_ylabel(lab, fontsize=wsstyle.TITLE_SIZE, labelpad=8)
    print(wsstyle.save(fig, "sd_van_gogh_fr_bfr_ladder"))
    for lab, m in zip(ROWS, ("unguided", "fr", "bfr")):
        print(f"{lab}: " + " ".join(f"{scores[lab, n]:.3f}" for n in DRAWS)
              + f"   below {THRESHOLD}: {sum(scores[lab, n] < THRESHOLD for n in DRAWS)}/{len(DRAWS)}")
        print("  summary: " + " ".join(f"{SUMMARY['sscd'][m][n]:.3f}" for n in DRAWS))


if __name__ == "__main__":
    main()

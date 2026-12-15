"""Random samples of the new runs next to their SSCD-nearest training image, for CelebA-HQ and CIFAR-10.

The same 20 random seeds (numpy RandomState(0) over the 2000 seeds) for both runs, so each block is
[FR renorm q0.99 | its SSCD NN | Dirichlet-FR renorm q0.99 | its SSCD NN] from the same x_T.
Scores and NN indices come from fidelity/results/sscd_n2000.csv; red score = above the real 0.99 quantile.
Writes figures/sscd_nn_grid_{celeba,cifar}.png.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/fidelity_summary"))
from sscd import EXP, references  # noqa: E402

RUNS = [("fr_renorm_q0.99", "FR"), ("fr_dirknn1_renorm_q0.99", "Dir-FR")]
N_SHOW, PER_ROW = 20, 4


def train_image(item):
    if isinstance(item, np.ndarray):
        return Image.fromarray(item)
    path, flip = item
    im = Image.open(path).convert("RGB")
    return im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im


for dataset in ["celeba", "cifar"]:
    exp = EXP[dataset]
    df = pd.read_csv(exp / "results/sscd_n2000.csv")
    thr = df.query("run == 'real'")["sim"].quantile(0.99)
    train, _ = references(dataset, 2000)
    seeds = np.sort(np.random.RandomState(0).choice(np.arange(10_000, 12_000), N_SHOW, replace=False))
    rows = N_SHOW // PER_ROW
    fig, axes = plt.subplots(rows, 4 * PER_ROW, figsize=(4 * PER_ROW * 1.1, rows * 1.75))
    for k, seed in enumerate(seeds):
        r, c0 = divmod(k, PER_ROW)
        for j, (run, short) in enumerate(RUNS):
            row = df[(df.run == run) & (df.seed == seed)].iloc[0]
            sample = Image.open(exp / "samples" / run / f"{seed:06d}.png").convert("RGB")
            nn = train_image(train[int(row.nn_idx)])
            a_s, a_n = axes[r, 4 * c0 + 2 * j], axes[r, 4 * c0 + 2 * j + 1]
            a_s.imshow(sample); a_n.imshow(nn.resize(sample.size))
            a_s.set_title(f"{short} {seed}\n{row.sim:.2f}", fontsize=6.5,
                          color="#ec4647" if row.sim > thr else "#191919")
            a_n.set_title("SSCD NN", fontsize=6.5, color="#666666")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(f"{dataset}: 20 random seeds, sample | SSCD nearest training image "
                 f"(red score > real q0.99 = {thr:.3f})", fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.05, hspace=0.45)
    out = Path(__file__).resolve().parent / "figures" / f"sscd_nn_grid_{dataset}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}; seeds {list(seeds)}")

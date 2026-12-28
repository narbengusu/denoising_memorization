"""Benchmark table and qualitative figures from the paired runs (experiments/*/fidelity). No sampling.

n = seeds per run, n_draw = SSCD-free samples per FID / Vendi draw: 10000 and 2000 (default, current round) or 2000
and 500 (first round). Reads results/sscd_n{n}.csv (copy scores and nearest training image),
results/fid*_sscdfree_n{n_draw}_of{n}.csv (first round: fid*_sscdfree_n500.csv) and results/vendi*_n{n}.csv
(fidelity), results/*/summary.csv (time per sample), and samples/{run}/{seed:06d}.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from evaluation.fidelity import CIFAR_LATE_RUNS
from plotting import wsstyle

COPY_COLOR = wsstyle.OKABE_ITO["vermilion"]
N, N_DRAW = 10_000, 2000


def fid_path(res, tag, n=N, n_draw=N_DRAW):
    """FID CSV of a round; the first round (n = 2000, n_draw = 500) has no _of{n} suffix."""
    path = Path(res) / f"fid{tag}_sscdfree_n{n_draw}_of{n}.csv"
    old = Path(res) / f"fid{tag}_sscdfree_n{n_draw}.csv"
    return old if not path.exists() and n == 2000 and old.exists() else path


def sscd_table(fidelity_dir, n=N):
    """(score [seed x run], nearest training index [seed x run], copy threshold = 0.99 quantile of the real row)."""
    s = pd.read_csv(Path(fidelity_dir) / f"results/sscd_n{n}.csv")
    threshold = float(s[s.run == "real"].sim.quantile(0.99))
    s = s[s.run != "real"]
    return (s.pivot(index="seed", columns="run", values="sim"), s.pivot(index="seed", columns="run", values="nn_idx"),
            threshold)


def table(fidelity_dir, labels, n=N, n_draw=N_DRAW):
    """One row per run in `labels` ({run: label}) plus the real row: % copies of the n samples, FID and Vendi
    (Inception and DINOv2, mean over 20 draws of n_draw non-copies), FID and Vendi on all n samples (fid_all_*,
    vendi_all_*; fid_all only from the current round), seconds per sample (from the largest run's summary)."""
    res = Path(fidelity_dir) / "results"
    score, _, threshold = sscd_table(fidelity_dir, n)
    seconds = pd.concat([pd.read_csv(f) for f in res.glob("*/summary.csv")])
    seconds = seconds.sort_values("n", ascending=False).drop_duplicates("method").set_index("method").sec_per_sample
    out = pd.DataFrame(index=["real", *labels])
    out["copies_pct"] = 100 * (score[list(labels)] > threshold).mean()
    for tag, name in [("", "inception"), ("_dinov2", "dinov2")]:
        fid = pd.read_csv(fid_path(res, tag, n, n_draw)).set_index("run")
        vendi = pd.read_csv(res / f"vendi{tag}_n{n}.csv").set_index("run")
        out[f"fid_{name}"], out[f"fid_{name}_std"] = fid.fid_mean, fid.fid_std
        out[f"vendi_{name}"] = vendi[f"vendi_sscdfree_n{n_draw}_mean"]
        out[f"vendi_{name}_std"] = vendi[f"vendi_sscdfree_n{n_draw}_std"]
        if "fid_all" in fid:
            out[f"fid_all_{name}"] = fid.fid_all
        out[f"vendi_all_{name}"] = vendi.vendi
    out["sec_per_sample"] = seconds
    out.index = ["Real"] + list(labels.values())
    return out, threshold


def latex(t):
    """The table as a LaTeX tabular (mean ± std; empty cells for the real row's copies and time)."""
    pm = lambda m, s, d: f"${m:.{d}f} \\pm {s:.{d}f}$"
    rows = []
    for name, r in t.iterrows():
        cells = [name, "" if name == "Real" else f"{r.copies_pct:.1f}"]
        cells += [pm(r[f"fid_{k}"], r[f"fid_{k}_std"], 1) for k in ("inception", "dinov2")]
        cells += [pm(r[f"vendi_{k}"], r[f"vendi_{k}_std"], 2) for k in ("inception", "dinov2")]
        cells += ["" if name == "Real" else f"{r.sec_per_sample:.2f}"]
        rows.append(" & ".join(cells) + r" \\")
    head = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & Copies (\%) $\downarrow$ & \multicolumn{2}{c}{FID $\downarrow$} & \multicolumn{2}{c}{Vendi $\uparrow$} & s / sample \\",
            r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
            r"Method & & Inception & DINOv2 & Inception & DINOv2 & \\", r"\midrule"]
    return "\n".join(head + rows[:1] + [r"\midrule"] + rows[1:] + [r"\bottomrule", r"\end{tabular}"])


def methods_figure(fidelity_dir, seeds, labels, train_image, name, n=N):
    """One block per run (generated sample with its SSCD score below, nearest training image), one row per seed.
    Scores above the copy threshold are drawn in vermilion. train_image(i) -> HxWx3 uint8 array. Saves figures/{name}.pdf."""
    score, nn, threshold = sscd_table(fidelity_dir, n)
    samples = Path(fidelity_dir) / "samples"
    n_blocks, n_rows = len(labels), len(seeds)
    width, left, right, top, bottom = wsstyle.FULL_WIDTH, 0.42, 0.04, 0.92, 0.04
    tile_gap, block_gap, row_gap = 0.04, 0.22, 0.30   # row_gap leaves room for the score
    tile = (width - left - right - n_blocks * tile_gap - (n_blocks - 1) * block_gap) / (2 * n_blocks)
    height = top + bottom + n_rows * tile + (n_rows - 1) * row_gap + 0.22
    fig = plt.figure(figsize=(width, height))
    rect = lambda x, y: [x / width, 1 - (y + tile) / height, tile / width, tile / height]
    block_x = [left + b * (2 * tile + tile_gap + block_gap) for b in range(n_blocks)]

    for i, seed in enumerate(seeds):
        y = top + i * (tile + row_gap)
        for b, run in enumerate(labels):
            images = [np.asarray(Image.open(samples / run / f"{seed:06d}.png").convert("RGB")),
                      train_image(int(nn.loc[seed, run]))]
            for j, image in enumerate(images):
                ax = fig.add_axes(rect(block_x[b] + j * (tile + tile_gap), y))
                ax.imshow(image, interpolation="nearest")
                wsstyle.strip_axes(ax)
                if i == 0:
                    ax.set_title(["Generated", "Nearest train"][j], fontsize=wsstyle.FONT_SIZE, pad=4)
                if b == 0 and j == 0:
                    ax.set_ylabel(f"seed {seed}", labelpad=6, fontsize=wsstyle.FONT_SIZE)
                if j == 0:
                    v = score.loc[seed, run]
                    ax.set_xlabel(f"SSCD {v:.2f}", fontsize=wsstyle.FONT_SIZE - 1, labelpad=3,
                                  color=COPY_COLOR if v > threshold else "black")

    for b, run in enumerate(labels):
        x0, x1 = block_x[b] / width, (block_x[b] + 2 * tile + tile_gap) / width
        fig.text(0.5 * (x0 + x1), 1 - 0.30 / height, labels[run], ha="center", va="bottom", fontsize=wsstyle.TITLE_SIZE)
    paths = wsstyle.save(fig, name)
    plt.show()
    return paths



# SSCD distribution figure: groups top to bottom, separated by a thin rule. FR rows: fr_q0.99 / fr_dirknn1_q0.99
# (CelebA-HQ) and CIFAR_LATE_RUNS (CIFAR-10).
GROUPS = [["real", "unguided"], ["fr_q0.99", "fr_dirknn1_q0.99", *CIFAR_LATE_RUNS], ["amg", "bm", "geosteer"]]
RUN_COLORS = {"real": "#8C8C8C", "unguided": "#3A3A3A", "fr_q0.99": wsstyle.METHOD_COLORS["fr"],
              "fr_dirknn1_q0.99": wsstyle.METHOD_COLORS["bayesian_fr"], CIFAR_LATE_RUNS[0]: wsstyle.METHOD_COLORS["fr"],
              CIFAR_LATE_RUNS[1]: wsstyle.METHOD_COLORS["bayesian_fr"], "amg": wsstyle.METHOD_COLORS["amg"],
              "bm": wsstyle.METHOD_COLORS["bm"], "geosteer": wsstyle.METHOD_COLORS["geosteer"]}


def _group(run):
    return next(i for i, g in enumerate(GROUPS) if run.split("_r")[0] in g or run in g)


def sscd_figure(fidelity_dir, labels, name, title=None, xlim=None, n=N):
    """Distribution of the SSCD score per run, real images on top. Each row: kernel density (upper half), the
    interquartile range (thick bar), the 5-95% range (thin bar) and the median (white dot); the share of copies is
    printed on the right. Shaded region: above the copy threshold. Saves figures/{name}.pdf."""
    from scipy.stats import gaussian_kde

    score, _, threshold = sscd_table(fidelity_dir, n)
    s = pd.read_csv(Path(fidelity_dir) / f"results/sscd_n{n}.csv")
    rows = [("real", "Real images", s[s.run == "real"].sim.to_numpy())]
    rows += [(run, label, score[run].to_numpy()) for run, label in labels.items()]

    lo, hi = xlim or (min(x.min() for *_, x in rows) - 0.03, 1.0)
    grid = np.linspace(lo, hi, 600)
    fs = wsstyle.FONT_SIZE
    fig, ax = plt.subplots(figsize=(wsstyle.HALF_WIDTH, 0.5 * len(rows) + 1.0))

    y, ys, prev = 0.0, [], None
    for run, label, x in rows:
        group = _group(run)
        if prev is not None and group != prev:
            ax.axhline(y - 0.75, color="#D9D9D9", lw=0.8, zorder=0)   # between the previous row and this group
            y += 0.35   # extra space between groups
        prev = group
        ys.append(y)
        color = RUN_COLORS.get(run, RUN_COLORS["geosteer"])
        g = grid[(grid >= x.min()) & (grid <= x.max())]   # the density is drawn over the observed range only
        density = gaussian_kde(x, bw_method=0.15)(g)
        height = 0.72 * density / density.max()
        ax.fill_between(g, y, y - height, color=color, alpha=0.30, lw=0, zorder=1)
        ax.plot(g, y - height, color=color, lw=1.3, zorder=2)
        q05, q25, q50, q75, q95 = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
        ax.plot([q05, q95], [y, y], color=color, lw=1.2, solid_capstyle="butt", zorder=3)
        ax.plot([q25, q75], [y, y], color=color, lw=4.5, solid_capstyle="butt", zorder=3)
        ax.plot([q50], [y], "o", ms=5.5, mfc="white", mec=color, mew=1.5, zorder=4)
        copies = 100 * (x > threshold).mean()
        if run != "real":
            ax.text(1.015, y - 0.15, f"{copies:.1f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=fs - 2, color="#1A1A1A")
        y += 1.0

    top = ys[-1] + 0.45
    ax.axvspan(threshold, hi, color=wsstyle.C["memorized"], alpha=0.07, lw=0, zorder=0)
    ax.axvline(threshold, color=wsstyle.C["memorized"], lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.text(threshold + 0.008, -0.95, "copy", color=wsstyle.C["memorized"], fontsize=fs - 2, ha="left", va="center")
    ax.text(1.015, -0.95, "Copies", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=fs - 2,
            color="#1A1A1A")

    ax.set_xlim(lo, hi)
    ax.set_ylim(top, -1.15)   # first row on top
    ax.set_yticks([v - 0.15 for v in ys], [label for _, label, _ in rows])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("SSCD score", fontsize=fs)
    if title:
        ax.set_title(title, fontsize=wsstyle.TITLE_SIZE, pad=8)
    fig.tight_layout()
    print(f"copy threshold {threshold:.3f}")
    paths = wsstyle.save(fig, name)
    plt.show()
    return paths

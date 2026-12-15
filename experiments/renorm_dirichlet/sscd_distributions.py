"""SSCD distributions (max cosine sim to train) for real, unguided, benchmarks, old FR and new renorm/q0.99 runs.

Threshold = 0.99 quantile of the real held-out images' SSCD scores (from sscd_n2000.csv).
Reads only existing result CSVs; writes figures/sscd_distributions.png.
With --drop-old: without the retired FR (old) and Bayes FR bootstrap (old) rows -> figures/sscd_distributions_reported.png.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DROP_OLD = "--drop-old" in sys.argv
OUT = Path(__file__).resolve().parent / "figures" / ("sscd_distributions_reported.png" if DROP_OLD
                                                      else "sscd_distributions.png")
DATASETS = {
    "CelebA-HQ (n=2000)": ("celeba_hq", 2000, ["spell_r29", "spell_r66"]),
    "CIFAR-10 (n=2000)": ("cifar10_openai", 2000, ["spell_r18", "spell_r36"]),
}
GRAY, DARK = "#9c9c9c", "#666666"
BENCH, OLD, NEW = "#f47230", "#257de0", "#00b894"


def runs(spell):
    return [("real", "real", GRAY), ("unguided", "unguided", DARK),
            ("amg", "AMG", BENCH), ("bm", "BM", BENCH),
            (spell[0], "SPELL small r", BENCH), (spell[1], "SPELL large r", BENCH),
            ("fr", "FR (old)", OLD), ("bayes_fr", "Bayes FR bootstrap (old)", OLD),
            ("fr_renorm_q0.99", "FR renorm q0.99", NEW),
            ("fr_dirknn1_renorm_q0.99", "Dirichlet-FR renorm q0.99", NEW)]


fig, axes = plt.subplots(1, 2, figsize=(12, 4.4 if DROP_OLD else 5.2), sharey=True)
for ax, (title, (d, n, spell)) in zip(axes, DATASETS.items()):
    res = ROOT / "experiments" / d / "fidelity" / "results"
    thr = pd.read_csv(res / "sscd_n2000.csv").query("run == 'real'")["sim"].quantile(0.99)
    df = pd.read_csv(res / f"sscd_n{n}.csv")
    spec = [r for r in runs(spell) if not (DROP_OLD and r[2] == OLD)]
    print(f"\n{title}   threshold (real q0.99) = {thr:.3f}")
    print(f"{'run':28s} {'median':>7s} {'q90':>7s} {'q99':>7s} {'%>thr':>7s}")
    for i, (key, label, color) in enumerate(spec):
        s = df.loc[df.run == key, "sim"].to_numpy()
        y = len(spec) - 1 - i
        v = ax.violinplot(s, positions=[y], orientation="horizontal", widths=0.85, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor(color); b.set_edgecolor("none"); b.set_alpha(0.55)
        q = np.quantile(s, [0.5, 0.9, 0.99])
        ax.plot([q[0]], [y], "o", color="#191919", ms=4, zorder=3)
        ax.plot([q[1]], [y], "|", color="#191919", ms=9, zorder=3)
        ax.plot([q[2]], [y], "x", color="#191919", ms=5, zorder=3)
        print(f"{label:28s} {q[0]:7.3f} {q[1]:7.3f} {q[2]:7.3f} {100*(s > thr).mean():7.1f}")
    ax.axvline(thr, color="#ec4647", ls="--", lw=1.2)
    ax.text(thr, len(spec) - 0.4, f" real q0.99 = {thr:.3f}", color="#ec4647", fontsize=9, va="bottom")
    ax.set_yticks(range(len(spec)))
    ax.set_yticklabels([lab for _, lab, _ in spec][::-1])
    ax.set_title(f"{title}   SPELL r = {spell[0][7:]} / {spell[1][7:]}", fontsize=11)
    ax.set_xlabel("SSCD (max cosine similarity to training set)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_ylim(-0.6, len(spec) - 0.1)
fig.text(0.5, 0.005, "dot = median,  | = 90th percentile,  x = 99th percentile.  "
         "gray: real/unguided, orange: benchmarks, " + ("" if DROP_OLD else "blue: old FR, ") + "green: new (renorm, q*=0.99)",
         ha="center", fontsize=8.5, color="#666666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT, dpi=150)
print(f"\nsaved {OUT.relative_to(ROOT)}")

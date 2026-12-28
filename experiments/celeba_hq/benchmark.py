"""CelebA-HQ (latent EDM): paper benchmark table and qualitative figures from the 10k paired runs.

Reads experiments/celeba_hq/fidelity/{results,samples}/ and data/celeba_hq/images/ (no sampling).
Prints the LaTeX table (Table 1 / Appendix) and writes:
  figures/celeba_hq_memorized.pdf
  figures/celeba_hq_memorized_main.pdf
  figures/celeba_hq_non_memorized.pdf

    python experiments/celeba_hq/benchmark.py [--table-only]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/celeba_hq/fidelity"))
import sscd_scores  # noqa: E402
from evaluation import benchmark  # noqa: E402
from plotting import wsstyle  # noqa: E402

FIDELITY = ROOT / "experiments/celeba_hq/fidelity"
N, N_DRAW = 10_000, 2000
RUNS = {"unguided": "Unguided", "fr_q0.99": "FR", "fr_dirknn1_q0.99": "Bayesian FR", "amg": "AMG",
        "bm": "Broken Memories", "geosteer": "GeoSteer"}
SEEDS = {"memorized": [10595, 10783, 10302, 11603, 10288, 11108],
         "non_memorized": [10576, 10530, 10018, 10938, 11229]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table-only", action="store_true", help="print table and LaTeX without building figures")
    args = p.parse_args()

    table, threshold = benchmark.table(FIDELITY, RUNS, N, N_DRAW)
    print(f"copy threshold (0.99 quantile of the real row): {threshold:.3f}")
    print(table.round(2).to_string())
    print()
    print(benchmark.latex(table))
    if args.table_only:
        return

    train, _ = sscd_scores.references(0)

    def train_image(i):
        path, flip = train[i]
        image = Image.open(path).convert("RGB").resize((256, 256), Image.BICUBIC)
        return np.asarray(image.transpose(Image.FLIP_LEFT_RIGHT) if flip else image)

    wsstyle.paper_style()
    print(benchmark.methods_figure(FIDELITY, SEEDS["memorized"], RUNS, train_image, "celeba_hq_memorized", N))
    print(benchmark.methods_figure(FIDELITY, SEEDS["memorized"][:3], RUNS, train_image, "celeba_hq_memorized_main", N))
    print(benchmark.methods_figure(FIDELITY, SEEDS["non_memorized"], RUNS, train_image, "celeba_hq_non_memorized", N))


if __name__ == "__main__":
    main()

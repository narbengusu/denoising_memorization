"""CIFAR-10 (OpenAI iDDPM): paper benchmark table and qualitative figures from the 10k paired runs.

Reads experiments/cifar10_openai/fidelity/{results,samples}/ and data/cifar-10-batches-py/ (no sampling).
Prints the LaTeX table (Table 1 / Appendix) and writes:
  figures/cifar10_openai_memorized.pdf
  figures/cifar10_openai_memorized_main.pdf
  figures/cifar10_openai_non_memorized.pdf

    python experiments/cifar10_openai/benchmark.py [--table-only]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data.cifar10 import load_cifar10  # noqa: E402
from evaluation import benchmark, sscd  # noqa: E402
from evaluation.fidelity import CIFAR_LATE_RUNS  # noqa: E402
from plotting import wsstyle  # noqa: E402

FIDELITY = ROOT / "experiments/cifar10_openai/fidelity"
N, N_DRAW = 10_000, 2000
RUNS = {"unguided": "Unguided", CIFAR_LATE_RUNS[0]: "FR", CIFAR_LATE_RUNS[1]: "Bayesian FR", "amg": "AMG",
        "bm": "Broken Memories", "geosteer": "GeoSteer"}
SEEDS = {"memorized": [11263, 11031, 10998, 11635, 10347, 10501, 11946, 11037, 10546, 10770, 10113, 11631, 10869],
         "non_memorized": [10033, 10342, 11593, 11085, 11252]}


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

    train = sscd.to_uint8(load_cifar10(split="train")[0])
    wsstyle.paper_style()
    print(benchmark.methods_figure(FIDELITY, SEEDS["memorized"], RUNS, lambda i: train[i], "cifar10_openai_memorized", N))
    print(benchmark.methods_figure(FIDELITY, SEEDS["memorized"][:3], RUNS, lambda i: train[i], "cifar10_openai_memorized_main", N))
    print(benchmark.methods_figure(FIDELITY, SEEDS["non_memorized"], RUNS, lambda i: train[i], "cifar10_openai_non_memorized", N))


if __name__ == "__main__":
    main()

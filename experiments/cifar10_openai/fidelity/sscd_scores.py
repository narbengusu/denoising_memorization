"""SSCD copy scores of every run in samples/ (and of 2000 real test images) against the 50k CIFAR-10 training images.

    .venv/bin/python experiments/cifar10_openai/fidelity/sscd_scores.py --n 10000   # real row stays 2000 (--n-real)

Writes results/sscd_n{n}.csv; descriptors cached in cache/sscd_descriptors.pt. Method: src/evaluation/sscd.py.
"""
import sys
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parents[2] / "src"))
from data.cifar10 import load_cifar10  # noqa: E402
from evaluation import sscd  # noqa: E402


def references(n_real):
    """(training images, real row): all 50k training images; n_real test images (randperm, seed 0)."""
    train, _ = load_cifar10(split="train")
    test, _ = load_cifar10(split="test")
    idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:n_real]
    return list(sscd.to_uint8(train)), list(sscd.to_uint8(test[idx]))


if __name__ == "__main__":
    sscd.main(EXP, references, __doc__.split("\n")[0])

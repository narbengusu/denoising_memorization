"""FID and Vendi of every reported CIFAR-10 run on its SSCD-free samples (Inception-v3 or DINOv2 features).

Reference: the 8000 CIFAR-10 test images outside the real row. Real row: the 2000 test images of sscd_scores.py.

    .venv/bin/python experiments/cifar10_openai/fidelity/fid_vendi.py features --model inception   # or dinov2
    .venv/bin/python experiments/cifar10_openai/fidelity/fid_vendi.py score --model inception

Needs results/sscd_n2000.csv (sscd_scores.py). Writes results/fid{,_dinov2}_sscdfree_n500.csv and
results/vendi{,_dinov2}_n2000.csv (never overwrites; --out-dir writes elsewhere). Method: src/evaluation/fidelity.py.
"""
import sys
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parents[2] / "src"))
from data.cifar10 import load_cifar10  # noqa: E402
from evaluation import fidelity as F  # noqa: E402

RUNS = F.RUNS + ["spell_r18", "spell_r36"]
REAL, REFERENCE = "floor_test2000_seed0", "test_heldout8000_seed0"   # feature-cache keys


def image_sets():
    test, _ = load_cifar10(split="test")
    perm = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))
    out = {REAL: F.TensorImages(test[perm[:F.N]]), REFERENCE: F.TensorImages(test[perm[F.N:]])}
    out.update({r + F.KEY: F.PngImages(p) for r, p in F.run_pngs(EXP, RUNS).items()})
    return out


if __name__ == "__main__":
    F.main(EXP, image_sets, RUNS, REAL, REFERENCE, __doc__.split("\n")[0])

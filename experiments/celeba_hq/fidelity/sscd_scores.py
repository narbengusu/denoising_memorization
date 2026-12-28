"""SSCD copy scores of every run in samples/ (and of 2000 held-out real faces) against the 200 fine-tuning images.

    .venv/bin/python experiments/celeba_hq/fidelity/sscd_scores.py --n 10000   # real row stays 2000 (--n-real)

Writes results/sscd_n{n}.csv; descriptors cached in cache/sscd_descriptors.pt. Method: src/evaluation/sscd.py.
"""
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import sscd  # noqa: E402

IMAGES = ROOT / "data/celeba_hq/images"
FINETUNE_IDX = ROOT / "experiments/celeba_hq/checkpoints/celeba_hq_finetune_train_idx.npy"


def held_out(n_real):
    """(sorted image files, held-out indices, real-row indices): real row = n_real faces outside the fine-tuning set
    (RandomState(0)); the FID reference is the rest of the held-out faces."""
    files = sorted(os.listdir(IMAGES))
    used = {int(i) % len(files) for i in np.load(FINETUNE_IDX)}
    rest = [i for i in range(len(files)) if i not in used]
    return files, rest, np.random.RandomState(0).choice(rest, n_real, replace=False)


def references(n_real):
    """(training images, real row): the 200 fine-tuning images, flipped where the fine-tuning latent is a mirror image."""
    files, _, real = held_out(n_real)
    train = [(IMAGES / files[i % len(files)], bool(i >= len(files))) for i in np.load(FINETUNE_IDX)]
    return train, [IMAGES / files[i] for i in real]


if __name__ == "__main__":
    sscd.main(EXP, references, __doc__.split("\n")[0])

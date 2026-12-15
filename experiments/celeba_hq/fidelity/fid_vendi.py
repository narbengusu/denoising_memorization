"""FID and Vendi of every reported CelebA-HQ run on its SSCD-free samples (Inception-v3 or DINOv2 features).

Reference: the ~27.8k CelebA-HQ faces outside the 200 fine-tuning images and the real row. Real row: the 2000
held-out faces of sscd_scores.py. All images at 256 x 256.

    .venv/bin/python experiments/celeba_hq/fidelity/fid_vendi.py features --model inception   # or dinov2
    .venv/bin/python experiments/celeba_hq/fidelity/fid_vendi.py score --model inception

Needs results/sscd_n2000.csv (sscd_scores.py). Writes results/fid{,_dinov2}_sscdfree_n500.csv and
results/vendi{,_dinov2}_n2000.csv (never overwrites; --out-dir writes elsewhere). Method: src/evaluation/fidelity.py.
"""
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP.parents[2] / "src"))
sys.path.insert(0, str(EXP))
from evaluation import fidelity as F  # noqa: E402
from sscd_scores import IMAGES, held_out  # noqa: E402

RUNS = F.RUNS + ["spell_r29", "spell_r66"]
REAL, REFERENCE = "real_heldout2000_seed0", "full_reference_minus_finetune_and_real2000"   # feature-cache keys


def image_sets():
    files, rest, real = held_out(F.N)
    reference = sorted(set(rest) - {int(i) for i in real})
    out = {REAL: F.PngImages([IMAGES / files[i] for i in real], 256),
           REFERENCE: F.PngImages([IMAGES / files[i] for i in reference], 256)}
    out.update({r + F.KEY: F.PngImages(p, 256) for r, p in F.run_pngs(EXP, RUNS).items()})
    return out


if __name__ == "__main__":
    F.main(EXP, image_sets, RUNS, REAL, REFERENCE, __doc__.split("\n")[0])

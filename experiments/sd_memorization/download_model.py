"""Run LOCALLY to fetch the pretrained Stable Diffusion v1-4 checkpoint (fp16
revision, ~2GB) used by Wen et al. "Detecting, Explaining, and Mitigating
Memorization in Diffusion Models" (ICLR 2024) to demonstrate verbatim
memorization of specific training prompts.

CompVis/stable-diffusion-v1-4, fp16 revision: not gated, no HF token needed.
"""
import os
from huggingface_hub import snapshot_download

REPO_ID = "CompVis/stable-diffusion-v1-4"
REVISION = "fp16"
LOCAL_DIR = os.path.join(os.path.dirname(__file__), "pretrained", "stable-diffusion-v1-4")

if __name__ == "__main__":
    path = snapshot_download(repo_id=REPO_ID, revision=REVISION, local_dir=LOCAL_DIR)
    print(f"downloaded {REPO_ID}@{REVISION} to {path}")

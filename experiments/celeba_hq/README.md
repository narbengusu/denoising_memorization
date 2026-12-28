# CelebA-HQ, latent EDM

EDM in the Stable Diffusion VAE latent space (4x32x32 latents of 256x256 faces), trained on all of CelebA-HQ and fine-tuned on 200 images until it memorizes. 32-step Heun sampler. Code: `src/models/celeba_hq_edm.py`.

**Setup:** place the 30k CelebA-HQ images in `data/celeba_hq/images/` (see `src/data/celeba_hq.py`).

| Step | Command / File | Writes |
|---|---|---|
| 1. VAE & latents | `01_download_vae.py`, `02_precompute_latents.py` | `pretrained/`, `checkpoints/celeba_hq_latents.pt` |
| 2. Train & fine-tune | `03_train.py`, `04_finetune.py` | `checkpoints/celeba_hq_edm{,_finetuned}.pt` |
| 3. 10k generations | `fidelity/generate.py --n 10000` (and `--methods amg bm geosteer`) | `fidelity/{samples,cache,results}/` |
| 4. Memorization & fidelity | `fidelity/sscd_scores.py --n 10000`, `fidelity/fid_vendi.py {features,score} --model {inception,dinov2}` | `fidelity/results/{sscd,fid*,vendi*}_n10000.csv` |
| 5. Tables & figures | `benchmark.py`, `noising_denoising_figure.py`, `guidance_window.ipynb` | `figures/celeba_hq_*.pdf`, `figures/supp_guidance_window.pdf` |

**Settings**
- Copy: SSCD score above the 0.99 quantile of 2,000 held-out real faces (0.491).
- Showcase seeds: memorized `10595, 10783, 10302, 11603, 10288, 11108`; non-memorized `10576, 10530, 10018, 10938, 11229`.
- FR: $k = 15$, window `0.35–1.0`, $\eta = 0.2$, $q^\star = 0.99$. Bayesian FR: per-seed $\mathrm{Dirichlet}(1)$ prior, renormalized in each step's $k$-NN group.
- Baselines: AMG ($c_3 = 10$, pixel-space NN), Broken Memories (threshold scale `0.1`, $k = 32$, $\gamma = 1$), GeoSteer ($a = 1$, $\rho = -1$, window `0.35–1.0`).

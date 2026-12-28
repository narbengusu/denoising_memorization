# Stable Diffusion v1.4 memorization

20 memorized prompts (Webster 2023; Chen et al. 2024), 10 paired DDPM draws each (50 steps, `fixed_small`, CFG 7.5, fp32 UNet).

**Setup:** run `download_model.py` to fetch `CompVis/stable-diffusion-v1-4` into `pretrained/stable-diffusion-v1-4/`. For LAION neighbor retrieval and Broken Memories calibration, point `LAION_META` to a local copy of `laion2B-en-aesthetic` parquet files (default: `data/laion2B-en-aesthetic/`).

Run from `experiments/sd_memorization/`:

| Step | Command | Writes |
|---|---|---|
| 1. Model | `python download_model.py` | `pretrained/stable-diffusion-v1-4/` |
| 2. Reference copies & LAION atoms | `python multiprompt_delayed.py draws=1` then `python laion_neighbors.py` | `cache/multiprompt_delayed/`, `cache/neighbors_laion/` |
| 3. FR / Bayesian FR ladder | `python multiprompt_delayed.py draws=10 copyatom atoms=filt knn=15 ladder=0.1,3 ladder_start=0.15 ladder_floor=0.05 ladder_max=0.3` | `cache/multiprompt_delayed/` |
| 4. Baselines (Wen, Ren, SAIL, AMG, BM, GeoSteer) | `python baselines_multiprompt.py` | `cache/baselines_multiprompt/` |
| 5. Figures & table | `python vg_paper_figure.py` and `python baselines_multiprompt_report.py paperfig` | `figures/sd_van_gogh_fr_bfr_ladder.pdf`, `figures/sd_baselines/*.pdf`, `figures/sd_baselines/table.tex` |

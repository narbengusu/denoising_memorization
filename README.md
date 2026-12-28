# Fisher-Rao guidance against memorization in diffusion models

```
src/
  guidance/               FR, Bayesian FR, Random perturbations, guided reverse loop
  baselines/              AMG, Broken Memories, GeoSteer, Wen, Ren, SAIL
  models/                 per-model loading, samplers and metrics
  data/                   CIFAR-10 and CelebA-HQ loaders
  evaluation/             SSCD copy scores, FID, Vendi, benchmark tables and figures
  plotting/               paper plotting styles (wsstyle, printstyle)
experiments/              one folder per experiment (sinusoid, cifar10_openai, celeba_hq, sd_memorization)
supplementary_figures/    model-free geometry figures
figures/                  every paper figure (PDF), reproduced by the code below
```

## Reproducing

```bash
pip install -r requirements.txt
```

Run each experiment's steps in order. Experiments are independent of each other.

- [`sinusoid`](experiments/sinusoid/README.md), with its [ablations](experiments/sinusoid/ablations/README.md) and `diversity_alpha_sweep.py`
- [`cifar10_openai`](experiments/cifar10_openai/README.md)
- [`celeba_hq`](experiments/celeba_hq/README.md)
- [`sd_memorization`](experiments/sd_memorization/README.md) (Stable Diffusion v1.4, 20 memorized prompts)

The supplementary figures are produced by `python supplementary_figures/finite_sample_resolution.py` and `python supplementary_figures/fisher_rao_field.py`.

`DEVICE` selects `cpu`, `mps`, or `cuda` (default: whichever GPU is available). Each seed has its own random streams, so results do not depend on device or batch size, up to floating-point rounding.

Weights (`checkpoints/`, `pretrained/`), run caches (`cache/`), and CSVs (`results/`) are written inside each experiment folder and are gitignored. Steps resume from `cache/`.

## Figures

| `figures/` | Made by |
|---|---|
| `sinusoid_pareto_N20.pdf`, `sinusoid_final_positions_N20.pdf` | `experiments/sinusoid/02_benchmark.ipynb` (+ `run_geosteer.py`) |
| `sinusoid_ablation_highlight.pdf` | `experiments/sinusoid/ablations/03_analysis.ipynb` |
| `cifar10_openai_{memorized,memorized_main,non_memorized}.pdf` | `experiments/cifar10_openai/benchmark.py` |
| `celeba_hq_{memorized,memorized_main,non_memorized}.pdf` | `experiments/celeba_hq/benchmark.py` |
| `celeba_hq_noising_denoising.pdf` | `experiments/celeba_hq/noising_denoising_figure.py` |
| `supp_guidance_window.pdf` | `experiments/celeba_hq/guidance_window.ipynb` |
| `sd_van_gogh_fr_bfr_ladder.pdf` | `experiments/sd_memorization/vg_paper_figure.py` |
| `sd_baselines/*.pdf` | `experiments/sd_memorization/baselines_multiprompt_report.py paperfig` |
| `supp_finite_sample_resolution.pdf` | `supplementary_figures/finite_sample_resolution.py` |
| `supp_fisher_rao_field.pdf` | `supplementary_figures/fisher_rao_field.py` |

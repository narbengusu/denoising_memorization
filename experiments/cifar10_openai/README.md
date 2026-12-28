# CIFAR-10, OpenAI's pretrained iDDPM

OpenAI's unconditional CIFAR-10 iDDPM (250 respaced DDPM steps). Code: `src/models/iddpm.py`, which clones `improved-diffusion` into `external/` on first use.

**Setup:** place CIFAR-10 in `data/cifar-10-batches-py/` and `cifar10_uncond_50M_500K.pt` (from [improved-diffusion](https://github.com/openai/improved-diffusion)) in `pretrained/`.

| Step | Command / File | Writes |
|---|---|---|
| 1. 10k generations | `fidelity/generate.py --n 10000` (and `--methods amg bm geosteer`) | `fidelity/{samples,cache,results}/` |
| 2. Memorization & fidelity | `fidelity/sscd_scores.py --n 10000`, `fidelity/fid_vendi.py {features,score} --model {inception,dinov2}` | `fidelity/results/{sscd,fid*,vendi*}_n10000.csv` |
| 3. Tables & figures | `benchmark.py` | `figures/cifar10_openai_*.pdf` |

**Settings**
- Copy: SSCD score above the 0.99 quantile of 2,000 real test images (0.895).
- Showcase seeds: memorized `11263, 11031, 10998, 11635, 10347, 10501, 11946, 11037, 10546, 10770, 10113, 11631, 10869`; non-memorized `10033, 10342, 11593, 11085, 11252`.
- FR: $k = 15$, window `0.35–1.0`, $\eta = 0.1$, $q^\star = 0.99$. Bayesian FR: per-seed $\mathrm{Dirichlet}(1)$ prior, renormalized in each step's $k$-NN group.
- Baselines: AMG ($c = 3$), Broken Memories (threshold scale `0.1`, $k = 250$, $\gamma = 1$), GeoSteer ($a = 1$, $\rho = -1$, window `0.35–1.0`).

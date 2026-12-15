# CelebA-HQ: 2000 paired generations

Every method from the same seeds (10000–11999), so each guided sample has an unguided twin. Model and samplers:
`src/models/celeba_hq_edm.py`; baseline operating points from `../06_benchmark.ipynb`. Memorization and fidelity are scored below.

| Run | Command (`.venv/bin/python experiments/celeba_hq/fidelity/generate.py --n 2000 ...`) |
|---|---|
| `unguided`, `fr_renorm_q0.99`, `fr_dirknn1_renorm_q0.99` (reported) | *(no flags)* |
| `amg`, `bm` | `--methods amg bm` |
| `spell_r*` (r = 29, 66) | `--methods spell --spell-radius R` |
| `fr`, `bayes_fr` (paper v1, legacy) | `--paper-v1` |

Other flags: `--window-lo`, `--window-hi`, `--eta`, `--q-target`, `--no-renorm`, `--prior-alpha`; non-default values get
their own run name, so they never write into the runs above. Resumable: cached seeds are skipped. A cache whose
settings differ makes the script exit (`--force-discard` overrides).

Writes `cache/{run}.pt`, `samples/{run}/*.png`, `results/{tag}/{per_seed,summary}.csv`.

## Memorization and fidelity

| Step | Does | Writes |
|---|---|---|
| `sscd_scores.py --n 2000` | SSCD score of every sample and of 2000 held-out faces: highest cosine similarity to the 200 fine-tuning faces | `results/sscd_n2000.csv` |
| `fid_vendi.py features --model {inception,dinov2}` | Features of the real row, the FID reference (the ~27.8k faces outside the fine-tuning set and the real row) and every run; only uncached sets | `cache/*_features*.pt` |
| `fid_vendi.py score --model {inception,dinov2}` | FID and Vendi on the non-copies | `results/{fid,vendi}{,_dinov2}_*.csv` |

- Copy: SSCD score above the 0.99 quantile of the real row (0.491).
- FID: 20 draws of 500 non-copies per run, mean ± std; the same n for every run. The real row shows what real data scores.
- Vendi: effective number of distinct samples (cosine kernel), on the same draws.
- Shared code: `src/evaluation/{sscd,fidelity}.py`. `score` never overwrites a CSV (`--out-dir` writes elsewhere).

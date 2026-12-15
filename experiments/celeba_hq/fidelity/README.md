# CelebA-HQ: 2000 paired generations

Every method from the same seeds (10000–11999), so each guided sample has an unguided twin. Model and samplers:
`src/models/celeba_hq_edm.py`; baseline operating points from `../06_benchmark.ipynb`. Memorization and fidelity are scored in
[`../../fidelity_summary`](../../fidelity_summary/README.md).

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

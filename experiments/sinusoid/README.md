# Sinusoid

2-D toy: $N = 20$ training points on $y = 0.6 \sin(2x)$, a small VP-SDE score net, 200-step Euler-Maruyama sampler. Code: `src/models/sinusoid.py`. CPU only.

| Step | Does | Writes |
|---|---|---|
| `01_train_score.ipynb` | Trains the score net (`N_DATA`, default 20) | `checkpoints/score_normal_N20.pt` |
| `run_geosteer.py` | Samples the GeoSteer grid on the same 50 paired seeds | `cache/geosteer_samples.pt` |
| `02_benchmark.ipynb` | Sweeps every method, builds Pareto and final-position figures | `figures/sinusoid_{pareto,final_positions}_N20.pdf`, `results/summary.csv` |
| `diversity_alpha_sweep.py` | Sweeps Bayesian FR Dirichlet $\alpha$ (memorization, fidelity, diversity) | `results/diversity_alpha_sweep.{csv,pdf}` |

**Settings**
- Memorized: $d_1/d_2 < 1/3$; training points closer than `0.05` count as one.
- Fidelity: mean squared distance to the curve.
- FR: $k = 5$, $q^\star = 0.99$, window = last 20% of sampling. Bayesian FR: per-sample Dirichlet prior ($\alpha = 1$), renormalized in each step's $k$-NN group.
- Baselines: AMG, Broken Memories, GeoSteer ($\rho \in \{0.75, 0.5, 0.25, 0, -0.25, -0.5, -1\}$ across five windows, $K = 1$, $a = 1$).

Ablations over many training sets ($N$, $w$, 10 seeds): [`ablations/`](ablations/README.md).

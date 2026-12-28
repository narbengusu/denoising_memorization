# Sinusoid ablations

FR ablations (projection, k, q*, window) and the AMG / Broken Memories / GeoSteer baselines over many sinusoid models:
N ∈ {20, 50} atoms, frequency w ∈ {2, 4, 8}, 10 training sets each. Model and sampler: `src/models/sinusoid_ablation.py`.

| Step | Does |
|---|---|
| `train.py` | Trains the score nets (`python train.py` for the whole grid) |
| `run_ablation.py`, `run_baselines.py` | Runs the FR ablation and baseline sweeps on every model → `results/` |
| `03_analysis.ipynb` | Frontiers, ablation tables, and highlight figure over N, w and the 10 training sets |

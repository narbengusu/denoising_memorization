# Sinusoid ablations

FR ablations (projection, k, q*, window) and the AMG / Broken Memories baselines over many sinusoid models:
N ∈ {20, 50} atoms, frequency w ∈ {2, 4, 8}, 10 training sets each. Model and sampler: `src/models/sinusoid_ablation.py`.

| Step | Does |
|---|---|
| `train.py` / `01_train_score.ipynb` | Trains the score nets (`python train.py` for the whole grid) |
| `02_ablation.ipynb` | Every ablation on one model and one sampling seed |
| `run_ablation.py`, `run_baselines.py` | The same sweeps on every model → `results/` |
| `03_analysis.ipynb` | Frontiers over N, w and the 10 training sets |

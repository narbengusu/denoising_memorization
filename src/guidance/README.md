# `src/guidance`

Model-agnostic guided sampling. Supply a base reverse step, a denoiser `y_fn`, and an energy `energy_fn(y) -> I(y)`.

| File | Contents |
|---|---|
| `driver.py` | `guided_reverse_loop`: adds a guidance correction to each reverse step inside a window. Correction is `eta * ‖base step‖ * grad/‖grad‖` (`trust_region`), or `lam * grad` if `lam` is given. `renorm=True` rescales the guided state to the norm of the unguided next state. Gradient builders: `make_autograd_guidance_fn` (ambient), `make_projected_guidance_fn` (tangent-projected, small `D` only). |
| `basic_fr.py` | Fisher-Rao energy over the k nearest training points; `q_target` tempers the softmax so it does not saturate. |
| `bayesian_fr.py` | Bayesian FR: one Dirichlet weight vector per sample, fixed over its trajectory, renormalized inside each step's k-NN group (`dirichlet_weights`, `knn_prior_fr_energy`). Legacy (paper v1): per-step Dirichlet bootstrap (`*_bb`). |
| `null_control.py` | Random perturbations: FR's step size and window, random direction. |

The paper uses `trust_region` only. The `lam`, `grad_clip` and tangent-projection paths are not used in any reported result.

Each sample's prior comes from its own seed (`bayesian_fr.prior_seed`); pass one `torch.Generator` per sample to `null_control`, so randomness never depends on the batch.

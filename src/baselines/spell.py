"""SPELL, sparse repellency (Kirchhof et al., ICML 2025, arXiv:2410.06025) as a memorization baseline.

The method is training free and post hoc: at every reverse step, after the denoiser predicts x0_hat and before the
scheduler update, push x0_hat out of L2 balls of radius r around a protected set {z_k} (Eq. 5),

    Delta(x0) = sum_k ReLU(r / ||x0 - z_k|| - 1) (x0 - z_k),      x0 <- x0 + lambda * Delta(x0)

so a prediction inside a ball is moved to (lambda times) its boundary and one outside every ball is untouched.
There is no guidance window: the ReLU is its own gate, and in practice it fires only at large t.

**Protected set.** The paper holds a fixed set of latents and retrieves from it with a coarse Faiss IVF index,
probing 1-10 Voronoi cells, so the repellency is already computed against an approximate neighbourhood of x0_hat
rather than the whole set. Here we instead pass the exact k nearest training atoms of x0_hat, recomputed at every
step -- the same neighbour set our own guidance uses. This keeps the retrieval identical across methods, so a
comparison isolates what each method does with the neighbours rather than how it found them.

**Hyperparameters.** lambda = 1.6 in the paper (overcompensation); r is model- and space-specific and none of the
paper's values transfer, so sweep it. Their recipe: sample one unguided batch, take the median pairwise distance
of the final samples, and sweep r from 0 to twice that (see median_pairwise_distance).

**Caveat from the paper.** The correction is applied to E[X_0|x_t] under the forward joint, so the Doob h-transform
justification holds for the reverse SDE sampler, not for the probability-flow ODE.
"""
import torch

LAMBDA = 1.6


def delta(x0, refs, radius):
    """Eq. 5 repellency for x0 [B, D] against refs [B, K, D] (per-sample protected sets).

    Returns [B, D]. Samples outside every ball get exactly zero, which is the point of the hard ReLU: unlike a
    smooth kernel it never perturbs a prediction that was not close to a protected point.
    """
    diff = x0[:, None, :] - refs                                  # [B, K, D]
    dist = diff.norm(dim=-1)                                      # [B, K]
    weight = torch.relu(radius / dist.clamp_min(1e-12) - 1.0)     # 0 outside the ball
    return (diff * weight[..., None]).sum(1)


def intra_batch_delta(x0, radius):
    """Eq. 7: the same repellency with the other samples' current x0_hat as references (batch diversity)."""
    diff = x0[:, None, :] - x0[None, :, :]                        # [B, B, D]
    dist = diff.norm(dim=-1)
    weight = torch.relu(radius / dist.clamp_min(1e-12) - 1.0)
    weight.fill_diagonal_(0.0)
    return (diff * weight[..., None]).sum(1)


def correct(x0, refs=None, radius=0.0, lam=LAMBDA, intra_batch=False):
    """x0 + lam * (static + intra-batch repellency). radius <= 0 is a no-op, so eta = 0 reproduces the base sampler."""
    if radius <= 0:
        return x0
    shift = torch.zeros_like(x0)
    if refs is not None:
        shift = shift + delta(x0, refs, radius)
    if intra_batch:
        shift = shift + intra_batch_delta(x0, radius)
    return x0 + lam * shift


def median_pairwise_distance(x):
    """The paper's radius-tuning scale: median pairwise L2 distance of a batch of unguided samples."""
    d = torch.cdist(x, x)
    iu = torch.triu_indices(len(x), len(x), offset=1)
    return d[iu[0], iu[1]].median().item()

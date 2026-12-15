"""Bayesian Fisher-Rao energy.

Bayesian FR (default): each sample draws one weight vector w ~ Dirichlet(alpha) over all N training atoms before
sampling (dirichlet_weights, seeded by prior_seed) and keeps it for its whole trajectory. At each step the prior over
the current k-NN group is w renormalized inside the group (knn_prior_fr_energy). One draw, no averaging.

make_fixed_prior_fr_energy_fn: the same fixed prior over all N atoms instead of the k-NN group (small toys, SD).

Legacy (paper v1, kept for reproduction only): soft_posterior_bb and the *_bb / make_knn_bayesian_* functions
average q over B fresh Dirichlet bootstrap draws at every step.

Temperature handling (beta_t = sigma_t^2, beta_soft floor) is shared with basic_fr.
"""
import torch
import torch.nn.functional as F

from . import basic_fr
from .driver import apply_projector


def dirichlet_log_prior(n, N, generator, dirichlet_alpha=1.0, device="cpu"):
    """log p [n, N], one p ~ Dirichlet(dirichlet_alpha * 1_N) per row (per sample), drawn on `generator`."""
    gamma = torch._standard_gamma(torch.full((n, N), float(dirichlet_alpha)), generator=generator).to(device)
    return torch.log((gamma / gamma.sum(-1, keepdim=True)).clamp_min(1e-12))


def make_fixed_prior_fr_energy_fn(atoms, log_prior, beta_t_fn, q_target=None, P_fn=None):
    """energy_fn(y) -> I [B] against all atoms [N, D], with fixed per-sample prior weights (no bootstrap average).

    q_i ∝ p_i exp(-E_i / beta), log_prior [B, N] = log p (rows aligned with y; draw once per sample, e.g. with
    dirichlet_log_prior, and keep it for the whole trajectory): each sample sees its own Laguerre cells.
    log_prior = 0 gives basic_fr's energy over all N atoms. q_target sets the plug-in (uniform-prior) q_max, as in
    make_knn_bayesian_fr_energy_fn. P_fn: optional tangent projector builder y -> P (see driver.apply_projector)."""
    atoms = atoms.detach()

    def energy_fn(y):
        g = y.unsqueeze(1) - atoms.unsqueeze(0)                       # [B, N, D]
        with torch.no_grad():
            sq_sorted = (g ** 2).sum(-1).sort(dim=1).values
            P = P_fn(y.detach()) if P_fn is not None else None
        if P is not None:
            g = apply_projector(P, g)
        beta_t = beta_t_fn()
        beta_col = beta_t.view(-1, 1)
        beta_soft = basic_fr.beta_soft_for(sq_sorted, q_target)
        if beta_soft is not None:
            beta_col = torch.maximum(beta_col, beta_soft.reshape(-1, 1).to(beta_col))
        E = 0.5 * (g ** 2).sum(-1)
        q = F.softmax(log_prior - E / beta_col, dim=-1)
        Eq_g = (q.unsqueeze(-1) * g).sum(1)
        Eq_g2 = (q * (g ** 2).sum(-1)).sum(1)
        return (Eq_g2 - (Eq_g ** 2).sum(-1)) / beta_t ** 2
    return energy_fn


def prior_seed(seed, draw=0):
    """CPU generator seed of the Dirichlet prior for sampling seed `seed` and prior draw `draw` (seeds < 10^6)."""
    return int(seed) + 1_000_000 * (int(draw) + 1)


def dirichlet_weights(N, seed, dirichlet_alpha=1.0, n=None):
    """w ~ Dirichlet(dirichlet_alpha * 1_N) [N] (or n rows [n, N]), float64 on CPU, from
    torch.Generator("cpu").manual_seed(seed).

    Drawn once per sample before sampling and kept for the whole trajectory; CPU float64 so the draw does not depend
    on the device or batch."""
    gen = torch.Generator("cpu").manual_seed(int(seed))
    shape = (N,) if n is None else (n, N)
    gamma = torch._standard_gamma(torch.full(shape, float(dirichlet_alpha), dtype=torch.float64), generator=gen)
    return gamma / gamma.sum(-1, keepdim=True)


def knn_prior_fr_energy(y, neighbors, nn_idx, weights, beta_t, beta_soft=None, P=None):
    """FR energy over the k nearest atoms with a fixed per-sample prior, renormalized inside the k-NN group.

    weights [B, N]: each sample's Dirichlet weights w over all N atoms (dirichlet_weights, fixed per sample).
    nn_idx [B, k]: the atoms of the current k-NN group. Prior p_i = w_i / sum_{j in group} w_j, then
    q_i ∝ p_i exp(-E_i / beta_soft) over the group. One draw, no averaging over draws.
    beta_soft: temperature floor from the uniform-prior q* bisection (basic_fr.beta_soft_for), as in basic_fr.
    P: optional tangent projector, applied to g before the energy (as in basic_fr.fisher_rao_energy).
    Returns (I [B], q [B, k], p [B, k])."""
    beta_col = beta_t.view(-1, 1)
    if beta_soft is not None:
        beta_col = torch.maximum(beta_col, beta_soft.reshape(-1, 1).to(beta_col))
    w = torch.gather(weights.cpu(), 1, nn_idx.cpu())                     # [B, k], float64 on CPU (MPS has no float64)
    p = (w / w.sum(-1, keepdim=True)).to(device=y.device, dtype=y.dtype)
    g = y.unsqueeze(1) - neighbors
    if P is not None:
        g = apply_projector(P, g)
    E = 0.5 * (g ** 2).sum(-1)
    q = F.softmax(torch.log(p.clamp_min(1e-30)) - E / beta_col, dim=-1)
    Eq_g = (q.unsqueeze(-1) * g).sum(1)
    Eq_g2 = (q * (g ** 2).sum(-1)).sum(1)
    return (Eq_g2 - (Eq_g ** 2).sum(-1)) / beta_t ** 2, q, p


# ---------------------------------------------------------------- legacy: per-step Dirichlet bootstrap (paper v1)

DEFAULT_B = 256
DEFAULT_DIRICHLET_ALPHA = 1.0


def soft_posterior_bb(y, neighbors, beta_t, B=None, dirichlet_alpha=None, return_var=False, beta_soft=None,
                       generator=None, P=None):
    """Bootstrap-averaged posterior over the k neighbors.

    P: optional tangent projector, applied to g before the posterior (as in basic_fr.fisher_rao_energy).
    beta_soft: optional per-sample temperature floor [B]; needed at high D, where the bootstrap alone stays one-hot.
    generator: torch.Generator, or a list with one per row of y (batch-independent draws); None uses the global RNG.
    Returns (q_mean [B, k], g [B, k, D]), plus the per-atom variance over draws if return_var."""
    B = B or DEFAULT_B
    dirichlet_alpha = dirichlet_alpha or DEFAULT_DIRICHLET_ALPHA
    k = neighbors.shape[1]
    beta_col = beta_t.view(-1, 1)
    # reshape(-1, 1): a [B] beta_soft against [B, 1] would broadcast to [B, B]
    beta_soft_col = (beta_col if beta_soft is None
                      else torch.maximum(beta_col, beta_soft.reshape(-1, 1).to(beta_col)))

    g = y.unsqueeze(1) - neighbors
    if P is not None:
        g = apply_projector(P, g)
    E = 0.5 * (g ** 2).sum(-1)

    concentration = torch.full((k,), dirichlet_alpha, device=y.device, dtype=y.dtype)
    if generator is None:
        p = torch.distributions.Dirichlet(concentration).sample((B,))
    elif isinstance(generator, (list, tuple)):
        gamma = torch.stack([torch._standard_gamma(concentration.expand(B, k).to(gen.device), generator=gen)
                             for gen in generator]).to(y.device)
        p = gamma / gamma.sum(-1, keepdim=True)          # [Bq, B, k]
    else:
        # Dirichlet.sample takes no generator, so normalize Gamma draws made on the generator's device
        gamma = torch._standard_gamma(concentration.expand(B, k).to(generator.device),
                                      generator=generator).to(y.device)
        p = gamma / gamma.sum(-1, keepdim=True)
    logp = torch.log(p.clamp_min(1e-12))
    if logp.dim() == 2:
        logp = logp.unsqueeze(0)
    logits = logp - E.unsqueeze(1) / beta_soft_col.unsqueeze(-1)  # [Bq, B, k]
    q_b = F.softmax(logits, dim=-1)
    q_mean = q_b.mean(dim=1)

    if return_var:
        q_var = q_b.var(dim=1)
        return q_mean, g, q_var
    return q_mean, g


def fisher_rao_energy_bb(y, neighbors, beta_t, B=None, dirichlet_alpha=None, P=None, beta_soft=None,
                          generator=None):
    """basic_fr.fisher_rao_energy with q replaced by soft_posterior_bb's q_mean. Returns (I, q_mean, g)."""
    q, g = soft_posterior_bb(y, neighbors, beta_t, B=B, dirichlet_alpha=dirichlet_alpha, beta_soft=beta_soft,
                              generator=generator, P=P)
    Eq_g = (q.unsqueeze(-1) * g).sum(1)
    Eq_g2 = (q * (g ** 2).sum(-1)).sum(1)
    I = (Eq_g2 - (Eq_g ** 2).sum(-1)) / beta_t ** 2
    return I, q, g


def make_knn_bayesian_fr_energy_fn(index, k, beta_t_fn, B=None, dirichlet_alpha=None, q_target=None,
                                    generator=None):
    """energy_fn(y) -> I [B]; q_target sets the plug-in q_max, so the achieved q_mean max is somewhat lower."""
    def energy_fn(y):
        with torch.no_grad():
            neighbors, sq_d = basic_fr.ann_query(index, y, k)
        I, _, _ = fisher_rao_energy_bb(y, neighbors, beta_t_fn(), B=B, dirichlet_alpha=dirichlet_alpha,
                                        beta_soft=basic_fr.beta_soft_for(sq_d, q_target),
                                        generator=generator)
        return I
    return energy_fn


def make_knn_bayesian_projected_energy_fn(index, k, beta_t_fn, B=None, dirichlet_alpha=None, q_target=None,
                                           generator=None):
    """energy_fn(y, P) -> I [B]; tangent-projected make_knn_bayesian_fr_energy_fn."""
    def energy_fn(y, P):
        with torch.no_grad():
            neighbors, sq_d = basic_fr.ann_query(index, y, k)
        I, _, _ = fisher_rao_energy_bb(y, neighbors, beta_t_fn(), B=B, dirichlet_alpha=dirichlet_alpha, P=P,
                                        beta_soft=basic_fr.beta_soft_for(sq_d, q_target),
                                        generator=generator)
        return I
    return energy_fn

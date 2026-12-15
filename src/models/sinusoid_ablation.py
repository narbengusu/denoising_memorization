"""Sinusoid ablations (rebuttal P1): FR / Bayesian FR variants and the geometry-free, NN-repulsion and random controls.

All samplers reuse sinusoid.py's guided sampler, window and step normalization (eta times the base step length), so a
variant changes only the guidance direction. Everything is deterministic given (run, seed): the initial and sampler
noise come from sinusoid._generator(run, seed), the Bayesian FR prior from sinusoid.prior_weights and the random
directions from a fixed seed offset (as sinusoid.fr and sinusoid.random).
"""
import torch

from guidance import basic_fr, bayesian_fr, driver
from models import sinusoid as S

BASELINE = dict(bayesian=False, kind="fr", k=S.FR_SETTINGS["k_neighbors"], q_target=S.FR_SETTINGS["q_target"],
                exact=False, at="denoised")


# ---------------------------------------------------------------- closed-form tangent projector (Eq. 8)

def make_tangent_projector(run, n_grid=40001):
    """projector_fn(y) -> P [B, 2, 2] = tau tau^T, with tau the unit tangent (1, A w cos(w u*)) of run's curve at the point
    closest to y (u* from a dense grid, spacing ~2e-4)."""
    u_range = run["cfg"]["u_range"] + 0.5
    u = torch.linspace(-u_range, u_range, n_grid, device=run["device"])
    w = run["w"]
    curve = S.manifold(u, w)

    def projector_fn(y):
        u_star = u[torch.cdist(y.detach(), curve).argmin(1)]
        tau = torch.stack([torch.ones_like(u_star), S.AMPLITUDE * w * torch.cos(w * u_star)], -1)
        tau = tau / tau.norm(dim=-1, keepdim=True)
        return tau[:, :, None] * tau[:, None, :]
    return projector_fn


# ---------------------------------------------------------------- energies

def make_energy(run, beta_t_fn, k, q_target, bayesian, kind, weights):
    """energy_fn(y, P=None) -> [B].

    kind 'fr':      tr Cov_q(Y) / beta_t^2, the FR energy (sinusoid.fr's energy when P is None).
    Entropies of the responsibilities q (they ignore how far apart the competing atoms are):
    kind 'entropy': -sum_i q_i log q_i, Shannon (order 1).
    kind 'gini':    1 - sum_i q_i^2, order-2 Tsallis entropy (the FR trace with atoms replaced by one-hot labels).
    kind 'qmax':    1 - max_i q_i, the order-infinity end (min-entropy -log max_i q_i).
    q is the plug-in softmax (FR) or the per-sample Dirichlet-prior posterior (Bayesian FR, weights [n, N] from
    sinusoid.prior_weights), with the q_target floor."""
    def energy_fn(y, P=None):
        with torch.no_grad():
            neighbors, sq_d, nn_idx = basic_fr.ann_query(run["index"], y, k, return_idx=True)
        floor = basic_fr.beta_soft_for(sq_d, q_target)
        if bayesian:
            I, q, _ = bayesian_fr.knn_prior_fr_energy(y, neighbors, nn_idx, weights, beta_t_fn(), beta_soft=floor, P=P)
        else:
            I, q, _ = basic_fr.fisher_rao_energy(y, neighbors, beta_t_fn(), P, beta_soft=floor)
        if kind == "fr":
            return I
        if kind == "entropy":
            return -(q * q.clamp_min(1e-12).log()).sum(-1)
        if kind == "gini":
            return 1 - (q ** 2).sum(-1)
        if kind == "qmax":
            return 1 - q.max(-1).values
        raise ValueError(kind)
    return energy_fn


def _denoiser(run, hold):
    """Tweedie D_t(z) at the current step's t (hold['t'] is set by the sampler before guidance is called)."""
    def denoise(z):
        a = run["alpha_bar"](hold["t"])[:, None]
        return (z - (1 - a).sqrt() * run["net"](z, hold["t"])) / a.sqrt()
    return denoise


# ---------------------------------------------------------------- samplers

def fr_variant(run, seed, n, eta, bayesian=False, kind="fr", k=BASELINE["k"], q_target=BASELINE["q_target"], exact=False,
               at="denoised", t_start=0.2, t_end=0.0):
    """FR / Bayesian FR with one or more ablations; the defaults (BASELINE) reproduce sinusoid.fr exactly.

    exact: project the differences y - Y_i onto the curve's tangent at y before the energy (Eq. 8).
    at: 'denoised' evaluates the energy at D_t(z_t) and differentiates through the denoiser;
        'noisy' evaluates it at z_t itself, against the same (unscaled) atoms, with a direct gradient.
    t_start, t_end: guidance window in diffusion time t / T, active while t_end <= t <= t_start (default: the last 20%
        of sampling, up to the final step, as sinusoid.FR_SETTINGS)."""
    weights = S.prior_weights(run, seed, n) if bayesian else None

    def guidance_fn_for(hold):
        y_fn = _denoiser(run, hold) if at == "denoised" else (lambda z: z)
        beta_t = lambda: (1 - run["alpha_bar"](hold["t"])).clamp_min(1e-4)
        energy = make_energy(run, beta_t, k, q_target, bayesian, kind, weights)
        if exact:
            return driver.make_projected_guidance_fn_chained(y_fn, energy, make_tangent_projector(run))
        return driver.make_autograd_guidance_fn(y_fn, energy)
    settings = {**S.FR_SETTINGS, "window_lo": 1 - t_start, "window_hi": 1 - t_end}   # in fraction of sampling done
    return S._guided(run, seed, n, eta, guidance_fn_for, settings)


def nn_repulsion(run, seed, n, eta):
    """Ungated push away from the nearest atom: ascend ||D_t(z_t) - Y_nn||^2 / 2 through the denoiser, so the direction
    is J^T (y - Y_nn) as FR's is J^T grad_y I."""
    def guidance_fn_for(hold):
        def energy(y):
            with torch.no_grad():
                nearest, _ = basic_fr.ann_query(run["index"], y, 1)
            return 0.5 * ((y - nearest[:, 0]) ** 2).sum(-1)
        return driver.make_autograd_guidance_fn(_denoiser(run, hold), energy)
    return S._guided(run, seed, n, eta, guidance_fn_for, S.FR_SETTINGS)


def random_v1(run, seed, n, eta):
    """Random unit directions with FR's per-step length (sinusoid.random)."""
    return S.random(run, seed, n, eta)


def displacement(x, reference):
    """Mean distance between paired final samples (same seed, so same initial and sampler noise)."""
    return (x - reference).norm(dim=-1).mean().item()


def random_v2(run, seed, n, target, reference, lo, hi, iters=14):
    """Random directions whose step scale eta_r is set (bisection on log eta_r in [lo, hi]) so the mean displacement
    from the paired unguided samples equals target. Returns (x, eta_r, achieved displacement).
    If target lies outside the displacements reached at lo and hi, returns the closer end."""
    run_at = lambda e: random_v1(run, seed, n, e)
    x_lo, x_hi = run_at(lo), run_at(hi)
    if displacement(x_hi, reference) <= target:
        return x_hi, hi, displacement(x_hi, reference)
    if displacement(x_lo, reference) >= target:
        return x_lo, lo, displacement(x_lo, reference)
    log_lo, log_hi = torch.log(torch.tensor(lo)), torch.log(torch.tensor(hi))
    for _ in range(iters):
        mid = 0.5 * (log_lo + log_hi)
        if displacement(run_at(mid.exp().item()), reference) < target:
            log_lo = mid
        else:
            log_hi = mid
    eta_r = (0.5 * (log_lo + log_hi)).exp().item()
    x = run_at(eta_r)
    return x, eta_r, displacement(x, reference)

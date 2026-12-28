"""GeoSteer-DM (arXiv:2611.01775, "Spectral Signatures of Memorization Basins in Diffusion Trajectories"),
Sec. 4.3, Alg. 1 and App. C, as a training-free memorization baseline.

At each active sampler step n, from the same current state x_n:
- base and anchor transitions x_base = S(x_n, u_n), x_anchor = S(x_n, 0) (zero model output for unconditional
  models; under CFG the anchor is the unconditional prediction), sharing any injected noise;
- the model-controlled displacement delta_n = x_base - x_anchor (Eqs. 4, 18);
- J = U S V^T of the curvature-equivalent Jacobian at x_n, P = V_K V_K^T from its K leading right singular vectors;
- x_{n+1} = x_anchor + a [I + (rho - 1) P] delta_n (Eq. 23).
Canonical controlled setting (App. C.5): full Jacobian, exact SVD, K = 1, a = 1, rho = -1 (Householder reflection
I - 2 v1 v1^T, norm preserving), recomputed at the already-steered state at every active step. Outside the window
the sampler is unchanged.

Curvature-equivalent operator (Eqs. 20-21, App. A.2):
- eps prediction: J = d eps / dx  (eps = -sigma score, so J = -sigma Hessian of log p_t);
- velocity / rectified flow on x_s = s x0 + (1 - s) z: J = s dv/dx - I  (= (1 - s) Hessian at the optimum).
Only the right singular subspace is used, so positive or negative scalar factors on J do not matter; an additive
identity does, which is why the RF transport term is removed.

The paper's active windows (App. E.5, CelebA32, 100-step samplers): DDIM transitions 60-98; RF Euler updates 20-89;
SD v1.4 (CFG, a = 0.7, power iteration instead of a full SVD) denoising indices 0-17 of DDIM-50. None of these
transfer to another model; the window is a required argument.

Usage inside a sampler step (x is the current, possibly already steered, state):

    jac = geosteer.batch_jacobian(lambda y: model(y, t), x)          # [B, D, D], eps prediction
    x_next = geosteer.steer(x_base, x_anchor, jac, a=1.0, rho=-1.0, K=1)
"""
import torch

A, RHO, K = 1.0, -1.0, 1          # canonical controlled-experiment setting (App. C.5)


def batch_jacobian(fn, x):
    """Per-sample Jacobian d fn(x)_b / d x_b, [B, D_out, D_in], for x [B, D] and a row-wise fn (no coupling across
    the batch, e.g. an MLP without batch norm). One backward pass per output dimension: cheap for low-dim toys."""
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        out = fn(x)
        rows = [torch.autograd.grad(out[:, i].sum(), x, retain_graph=i + 1 < out.shape[1])[0]
                for i in range(out.shape[1])]
    return torch.stack(rows, 1)


def rf_operator(jac_v, s):
    """Eq. 21: curvature-equivalent RF operator s dv/dx - I from the velocity Jacobian [B, D, D]; s scalar or [B]."""
    s = torch.as_tensor(s, dtype=jac_v.dtype, device=jac_v.device).reshape(-1, 1, 1)
    return s * jac_v - torch.eye(jac_v.shape[-1], dtype=jac_v.dtype, device=jac_v.device)


def leading_right_singular(jac, k=K):
    """[B, D, k]: the k leading right singular vectors of each J (exact SVD)."""
    return torch.linalg.svd(jac, full_matrices=False).Vh[:, :k, :].transpose(1, 2)


def steer_displacement(delta, jac, a=A, rho=RHO, k=K):
    """Eq. 23: a [I + (rho - 1) V_k V_k^T] delta for delta [B, D] and J [B, D, D]."""
    v = leading_right_singular(jac, k)
    along = (v @ (v.transpose(1, 2) @ delta[..., None]))[..., 0]
    return a * (delta + (rho - 1) * along)


def steer(x_base, x_anchor, jac, a=A, rho=RHO, k=K):
    """x_anchor + a [I + (rho - 1) P] (x_base - x_anchor)."""
    return x_anchor + steer_displacement(x_base - x_anchor, jac, a, rho, k)


# Matrix-free v1 for high-dimensional models (App. C.5, the paper's Stable Diffusion recipe): power iteration on
# J^T J, J v by a central finite difference with step H, J^T u by an autograd vector-Jacobian product; POWER_ITERS
# iterations from a random start, WARM_ITERS when warm-started from the previous step's direction.
H, POWER_ITERS, WARM_ITERS = 0.3, 5, 2


def power_right_singular(fn, x, v=None, iters=POWER_ITERS, h=H, generator=None):
    """Leading right singular vector of J = d fn / dx at x [B, D] (fn row-wise, [B, D] -> [B, D]), unit rows [B, D].
    v: warm start [B, D] (else Gaussian from `generator`). Each iteration: one central difference (2 fn calls) for
    J v and one fn forward + backward for J^T (J v)."""
    if v is None:
        v = torch.randn(x.shape, generator=generator, device="cpu" if generator is None else generator.device).to(x)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x = x.detach()
    for _ in range(iters):
        with torch.no_grad():
            jv = (fn(x + h * v) - fn(x - h * v)) / (2 * h)
        x_in = x.clone().requires_grad_(True)
        with torch.enable_grad():
            jtjv = torch.autograd.grad(fn(x_in), x_in, grad_outputs=jv)[0]
        v = jtjv / jtjv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v.detach()


def steer_along(delta, v, a=A, rho=RHO):
    """Eq. 23 with K = 1 and a given unit direction v [B, D]: a [delta + (rho - 1) (v . delta) v]."""
    return a * (delta + (rho - 1) * (delta * v).sum(-1, keepdim=True) * v)

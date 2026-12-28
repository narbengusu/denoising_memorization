"""SAIL, Sharpness-Aware Initialization for Latent diffusion (Jeon, Kim and No, ICML 2025, arXiv:2412.04140 v5),
and its first-step sharpness detection metric, for Stable Diffusion v1.4 (epsilon prediction, CFG).

The paper has no equation numbers; references are to sections, lemmas, Alg. 2 and App. D. Official code:
github.com/Dongjae0324/sharpness_memorization_diffusion (commit f4ee4b8), local_model/pipe.py (cited as pipe.py:<line>),
mitigate_mem.py, detect_mem.py.

Notation. s(x) = -eps(x) / sigma_t is the score, sigma_t = sqrt(1 - abar_t); s_delta(x) = s(x, c) - s(x, empty) is the
CFG direction (Wen et al. 2024's metric is ||s_delta||); H_delta = d s_delta / dx = H(x, c) - H(x) is the difference of
the conditional and unconditional Hessians of log p_t.

- Detection metric (Sec. 4.4, Table 1): ||H_delta(x_t) s_delta(x_t)||^2 at the first sampling step t = T - 1, one
  Hessian-vector product. Lemma 4.3 motivates it: for a Gaussian, E||H s||^2 = -tr(H^3), an "amplified" trace of the
  Hessian. Code (pipe.py:601-655): forward-mode torch.func.jvp of the score difference along v = s_delta (a J v product,
  not a symmetrised Hessian), returns the unsquared norm, averaged over the n generations of a prompt (detect_eval.py).
  We return the unsquared per-sample norm as the code (same ranking per sample as the paper's square).
- Mitigation objective (Sec. 5.1): minimise over the initial noise x_T
      ||H_delta(x_T) s_delta(x_T)||^2 - alpha log p_G(x_T),     p_G the standard Gaussian,
  with the Hessian term replaced by a finite difference ("Taylor expansion around x_T") to avoid a third-order backward:
      L_SAIL(x_T) = ||s_delta(x_T + delta s_delta(x_T)) - s_delta(x_T)||^2 + alpha ||x_T||^2.
  Alg. 2: gradient descent on L_SAIL from x_T ~ N(0, I) until L_SAIL <= l_thres ("early stopping ... to ensure
  initializations remain close to the Gaussian"), step 3 "Normalize s_delta(x_T) with delta". The optimised x_T is
  then sampled with the unchanged sampler; prompt and model are untouched.
- Timestep: the first sampling step only, t = timesteps[0] (= 981 for SD v1.4 with 50 "leading" steps, both for the
  paper's DDIM and our DDPM scheduler, so the argument t is TIMESTEPS[0] of multiprompt_delayed.py).

Hyperparameters (SD v1.4):
- alpha = 0.05 (App. D.2; code pipe.py:543). SD v2.0 uses 0.01. "Generated results are largely insensitive to alpha."
- l_thres = 8.2 (code default, mitigate_mem.py:70); the paper sweeps l_thres in {7.6, 7.8, 8.2, 8.6, 9} (App. D.2) and
  plots the SSCD-CLIP trade-off over that grid (Fig. 6), so l_thres is the method's strength knob; 8.2 is the middle.
- Optimiser Adam, lr 0.05 (Sec. 5.2 "Adam optimizer at a learning rate of 0.05"; mitigate_mem.py:71).
- max_steps = 100 Adam updates. The paper's Alg. 2 loops until the threshold is met and gives no cap; the code caps
  at 10 (mitigate_mem.py:73, "may hurt gaussianity") but then discards a failing latent and retries (see below). We
  follow Alg. 2: optimise until L <= l_thres, with 100 only as a safety cap so a run cannot hang. Report the
  acceptance rate and the step counts (info "accepted", "steps"); a latent still failing at 100 is flagged.
- delta = 1 in latent units: the code perturbs along the unit vector eps_delta / ||eps_delta|| (pipe.py:533, 535);
  the paper gives no value for delta.
- The paper's batch of candidates (code: miti_budget = 8 latents from torch.manual_seed(42), keep the first ipp that
  pass, mitigate_mem.py:72, pipe.py:520-560) is not used: see "Pairing" below.

**The paper's formula and the paper's hyperparameters are inconsistent; the hyperparameters only fit the code's loss.**
With alpha = 0.05 the paper's alpha ||x_T||^2 alone is about 0.05 * 16384 = 819 for a typical 4x64x64 latent, so
L_SAIL <= l_thres = 8.2 is unreachable. The official loss (pipe.py:530-543) is instead
      L_code(x_T) = ||eps_delta(x_T + u)|| + alpha ||x_T||,     u = eps_delta(x_T) / ||eps_delta(x_T)||,
with three differences from Sec. 5.1: (i) both norms unsquared (alpha ||x_T|| ~ 6.4, leaving ~1.8 of the 8.2 budget
for the first term); (ii) the "- s_delta(x_T)" of the finite difference is missing, so the first term is Wen's metric
evaluated at a point shifted by one latent unit, ~ ||eps_delta(x_T) + J_delta u||, not the Hessian term (App. D.2 says
the plain Wen-metric objective "fails to converge"; the code's objective is close to it); (iii) epsilon instead of score
units (a factor sigma_981 = 0.997, negligible). Since the published alpha and l_thres are on the code's scale, the
default objective="code" is the code's loss; objective="paper" is the Sec. 5.1 formula (squared norms, score units,
finite difference with the subtraction), for which alpha and l_thres must be given explicitly: the paper has no values
on that scale. This is the main open choice of this baseline.

**Direction evaluated at the initial latent in the code (we recompute it, as Alg. 2).** pipe.py:522-523 builds
lat_single = cat([scale_model_input(lat)] * 2) once, before the optimisation loop; DDIM's scale_model_input returns its
input and torch.cat copies it, so the first UNet pass (and hence the direction u, pipe.py:530-533) is evaluated at the
initial x_T in every iteration, while the shifted pass uses the current x_T (pipe.py:535); the gradient through u is
still applied to x_T. Alg. 2 recomputes s_delta(x_T) at every iteration; we follow the paper.
direction_at_init=True reproduces the code (objective="code" only).

**Stopping, retries and pairing.** Code: each candidate is tested before each update (pipe.py:550), and accepted at
the first iterate with loss <= l_thres, so a latent already below the threshold (typical for non-memorised prompts) is
returned unchanged. If fewer than ipp candidates pass within max_steps, the code reruns the same seed, and every third
failure raises l_thres by 0.1 and draws a new random seed (pipe.py:573-580); as accepted latents are kept across reruns
and a rerun of the same seed repeats the same trajectory, the returned batch can contain duplicate latents. We keep the
per-latent first-passing-iterate rule but never reseed or raise the threshold, so the SAIL draw starts from the same
seeded latent as the unguided draw and the comparison is paired. Instead of the code's retries we let Alg. 2 run to
convergence (max_steps = 100 rather than 10), so hard (memorised) latents are not returned half-optimised; a latent
that still never passes within max_steps is returned after max_steps updates (we also test that last iterate, which the code computes but never tests), flagged
accepted = False in the info. The threshold escalation is a fallback for the code's fixed batch size, not part of the
method in the paper.

**Precision.** The official scripts run everything in bfloat16 (mitigate_mem.py:11-12, detect_mem.py:19-20; the JVP
under fp32 autocast, pipe.py:627). Our UNet is fp32, so loss values near l_thres can differ slightly from the code's.

**Sampler.** The paper samples with DDIM (eta = 0) and motivates SAIL by the deterministic noise-to-image map
(Sec. 5.1 "linked to the deterministic nature of ODE samplers"). Our SD sampler is DDPM fixed_small with seeded step
noise, so x_T no longer determines the image; SAIL is applied unchanged (only x_T is replaced), but its premise is
weaker under our sampler: this is a structural handicap of SAIL in our comparison and must be stated wherever SAIL
results are reported (a DDIM run for SAIL alone would remove it but break the pairing with our draws). Note also that our draws of one prompt share the initial latent (copy seed) and differ only
in the step-noise seed, so SAIL gives one optimised latent per (prompt, initial seed), reused for all noise seeds.

**Unconditional models (CIFAR-10 iDDPM, CelebA-HQ EDM).** SAIL and its detection metric are defined only through
the conditional-unconditional difference s_delta, H_delta (Sec. 4.4, 5.1, Alg. 2) and are evaluated only on SD
v1.4 / v2.0. The paper's unconditional sharpness quantities are analysis tools, not a metric or a mitigation: the
eigenvalues of H(x_t) for the 2D mixture (Fig. 1, App. C, unconditional), Lemma 4.1 (E||s(x)||^2 = -tr H) and
Lemma 4.3 (E||H s||^2 = -tr H^3) stated for an unconditional Gaussian; the MNIST experiment is class-conditional with
CFG (App. C). An unconditional adaptation (not implemented) would replace s_delta, H_delta by s, H:
      L(x_T) = ||s(x_T + delta s_hat) - s(x_T)||^2 + alpha ||x_T / sigma_T||^2,   s_hat = s(x_T) / ||s(x_T)||.
It degenerates at the first step: at t = T the marginal is ~N(0, sigma_T^2 I), so s(x) ~ -x / sigma_T^2 and
H ~ -I / sigma_T^2, and the term is ~ ||x_T||^2 / sigma_T^4 plus a small data-dependent residual: it mostly shrinks
||x_T||, duplicating the Gaussian term. The conditional difference cancels that shared Gaussian part; an unconditional
version would need to remove it (s(x) + x / sigma_T^2) or move to a later timestep, both outside the paper. For EDM,
x_T has std sigma_max = 80 and the CelebA-HQ sampler is deterministic (Heun), for iDDPM it is stochastic.

Usage (multiprompt_delayed.py: unet, TIMESTEPS, ABAR, state["emb"] = cat([uncond, cond]), and a sample() that accepts
an initial latent instead of building it from init_seed):

    from baselines import sail
    x_T = randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(copy_seed),
                       device=torch.device(device), dtype=torch.float16).float()     # same latent as the unguided draw
    uncond, cond = state["emb"].chunk(2)
    x_sail, info = sail.optimize_initial_latent(unet, x_T, TIMESTEPS[0], uncond, cond)   # once per prompt
    # then, for each noise seed n: the unguided DDPM loop from x_sail with torch.Generator("cpu").manual_seed(n)
    score = sail.sharpness_metric(unet, x_T, TIMESTEPS[0], uncond, cond, ABAR[TIMESTEPS[0]])   # detection, [B]
"""
from contextlib import contextmanager

import torch

ALPHA_SD14 = 0.05                                   # App. D.2; pipe.py:543
L_THRES_SD14 = 8.2                                  # mitigate_mem.py:70
L_THRES_GRID_SD14 = (7.6, 7.8, 8.2, 8.6, 9.0)       # App. D.2
LR, MAX_STEPS, DELTA = 0.05, 100, 1.0               # Sec. 5.2 / mitigate_mem.py:71; Alg. 2 (to convergence, safety cap); pipe.py:533


def _flat_norm(v):
    return v.flatten(1).norm(dim=1)


def _per_sample(v, like):
    return v.reshape(-1, *([1] * (like.ndim - 1)))


def eps_pair(unet, x, t, emb_uncond, emb_cond):
    """(eps(x, empty), eps(x, c)) in fp32 for x [B, 4, 64, 64]; embeddings [1 or B, 77, 768]."""
    B = len(x)
    emb = torch.cat([emb_uncond.expand(B, -1, -1), emb_cond.expand(B, -1, -1)])
    p = next(unet.parameters())
    e = unet(torch.cat([x, x]).to(p.dtype), t, encoder_hidden_states=emb.to(p.dtype)).sample.float()
    return e.chunk(2)


def eps_delta(unet, x, t, emb_uncond, emb_cond):
    """eps(x, c) - eps(x, empty) = -sigma_t s_delta(x)."""
    e_u, e_c = eps_pair(unet, x, t, emb_uncond, emb_cond)
    return e_c - e_u


def sail_loss(unet, x, t, emb_uncond, emb_cond, alpha=ALPHA_SD14, objective="code", delta=DELTA, abar_t=None,
              x_direction=None):
    """Per-sample (loss, sharpness term, prior term), each [B]; differentiable in x.

    objective="code": ||eps_delta(x + u)|| + alpha ||x||, u = eps_delta(x) / ||eps_delta(x)|| (pipe.py:530-543).
    objective="paper": ||s_delta(x + delta s_hat) - s_delta(x)||^2 + alpha ||x||^2, s_hat = s_delta / ||s_delta||
    (Sec. 5.1, Alg. 2 steps 3-5); needs abar_t. x_direction: tensor whose value is used for the direction pass
    (code reproduction, see the module docstring); default x."""
    x_dir = x if x_direction is None else x_direction
    d = eps_delta(unet, x_dir, t, emb_uncond, emb_cond)
    if objective == "code":
        u = d / _per_sample(_flat_norm(d), d)
        sharp = _flat_norm(eps_delta(unet, x + u, t, emb_uncond, emb_cond))
        prior = _flat_norm(x)
    elif objective == "paper":
        if abar_t is None:
            raise ValueError("objective='paper' needs abar_t (score = -eps / sqrt(1 - abar_t))")
        sigma = float((1 - torch.as_tensor(abar_t, dtype=torch.float64)).sqrt())
        s = -d / sigma
        s_hat = s / _per_sample(_flat_norm(s), s)
        s_shift = -eps_delta(unet, x + delta * s_hat, t, emb_uncond, emb_cond) / sigma
        sharp = _flat_norm(s_shift - s) ** 2
        prior = _flat_norm(x) ** 2
    else:
        raise ValueError(f"objective must be 'code' or 'paper', got {objective!r}")
    return sharp + alpha * prior, sharp, prior


def optimize_initial_latent(unet, x_T, t, emb_uncond, emb_cond, alpha=None, l_thres=None, lr=LR,
                            max_steps=MAX_STEPS, objective="code", delta=DELTA, abar_t=None,
                            direction_at_init=False):
    """SAIL (Alg. 2) from the given initial latents x_T [B, 4, 64, 64]; returns (x_sail, info).

    alpha / l_thres default to the SD v1.4 values (0.05 / 8.2) for objective="code" and must be given for "paper".
    Each latent is returned at its first iterate with loss <= l_thres (iterate 0 = x_T itself), else after max_steps
    Adam updates. info: accepted [B] bool, steps [B] (updates applied to the returned latent), loss / sharp / prior [B]
    of the returned latent, history (per evaluated iterate, the [B] losses). The UNet should have requires_grad False.
    """
    if objective == "paper" and (alpha is None or l_thres is None):
        raise ValueError("objective='paper': the published alpha / l_thres are on the code's scale; pass both")
    alpha = ALPHA_SD14 if alpha is None else alpha
    l_thres = L_THRES_SD14 if l_thres is None else l_thres
    if direction_at_init and objective != "code":
        raise ValueError("direction_at_init reproduces the official code; use it with objective='code'")
    B = len(x_T)
    x_init = x_T.detach().float().clone()
    x = x_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    out = x_init.clone()
    accepted = torch.zeros(B, dtype=torch.bool, device=x.device)
    steps = torch.full((B,), max_steps, dtype=torch.long)
    keep = {k: torch.zeros(B) for k in ("loss", "sharp", "prior")}
    history = []
    with torch.enable_grad():
        for k in range(max_steps + 1):
            # value x_init, gradient identity to x: the code's stale first pass (pipe.py:522-523)
            x_dir = x_init + (x - x.detach()) if direction_at_init else None
            loss, sharp, prior = sail_loss(unet, x, t, emb_uncond, emb_cond, alpha, objective, delta, abar_t, x_dir)
            history.append(loss.detach().cpu())
            new = (loss.detach() <= l_thres) & ~accepted
            last = k == max_steps
            take = new | (~accepted & last)
            if take.any():
                out[take] = x.detach()[take]
                steps[take.cpu()] = k
                for name, v in (("loss", loss), ("sharp", sharp), ("prior", prior)):
                    keep[name][take.cpu()] = v.detach().cpu()[take.cpu()]
            accepted |= new
            if accepted.all() or last:
                break
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()          # latents are independent: summing keeps per-sample gradients
            opt.step()
    info = {"accepted": accepted.cpu(), "steps": steps, **keep, "history": history, "objective": objective,
            "alpha": alpha, "l_thres": l_thres, "lr": lr, "max_steps": max_steps, "delta": delta,
            "direction_at_init": direction_at_init}
    return out.to(x_T.dtype), info


@contextmanager
def _jvp_mode(device):
    """Flash / memory-efficient SDPA kernels have no forward-mode AD on CUDA (as pipe.py:19-39)."""
    if device.type != "cuda":
        yield
        return
    flash, mem = torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    try:
        yield
    finally:
        torch.backends.cuda.enable_flash_sdp(flash)
        torch.backends.cuda.enable_mem_efficient_sdp(mem)


def sharpness_metric(unet, x, t, emb_uncond, emb_cond, abar_t, method="jvp", fd_step=1e-2):
    """||H_delta(x) s_delta(x)|| per sample [B], score units (Sec. 4.4; pipe.py:605-654), at timestep t (the paper's
    detection uses the first step, t = timesteps[0]); the paper's metric is its square.

    method="jvp": exact forward-mode J v (torch.func.jvp, as the code). method="fd": central difference of s_delta
    along the unit direction, step fd_step in latent units (ours; for backends without forward-mode AD, e.g. a UNet
    with gradient checkpointing enabled)."""
    sigma = float((1 - torch.as_tensor(abar_t, dtype=torch.float64)).sqrt())
    x = x.detach().float()

    def s_delta(y):
        return -eps_delta(unet, y, t, emb_uncond, emb_cond) / sigma

    with torch.no_grad():
        v = s_delta(x)
    if method == "jvp":
        with _jvp_mode(x.device):
            _, hv = torch.func.jvp(s_delta, (x,), (v,))
    elif method == "fd":
        n = _per_sample(_flat_norm(v), v)
        with torch.no_grad():
            hv = (s_delta(x + fd_step * v / n) - s_delta(x - fd_step * v / n)) / (2 * fd_step) * n
    else:
        raise ValueError(f"method must be 'jvp' or 'fd', got {method!r}")
    return _flat_norm(hv.detach())

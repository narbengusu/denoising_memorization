"""Full text-conditional AMG (Chen, Liu and Xu, CVPR 2024, arXiv:2404.00922) for Stable Diffusion v1.4.

Official code: github.com/chenchen-usyd/AMG, SD part in the submodule github.com/chenchen-usyd/AMG-sd (commit d76d4c8),
files scripts/txt2img.py and ldm/models/diffusion/ddim.py; cited below as txt2img.py:L and ddim.py:L. The unconditional
dissimilarity-only version (nL2, pixel training set) is amg_paper.py; nothing of it is reused here because SD uses SSCD,
a different threshold and the two CFG terms.

Method (paper Sec. 4-5). At every reverse step, with the CFG prediction eps = eps(x_t) + s0 (eps(x_t, y) - eps(x_t))
(Eq. 7, s0 = 7.5 the CFG scale, diffusers convention):

    x0_hat  = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t)                         (Eq. 12; decoded by the VAE, Supp. D)
    sigma_t = E(D(x0_hat))^T E(n0),  n0 = argmax_n E(D(x0_hat))^T E(n)          (Eq. 9; E = SSCD, n over training images)
    s1 = max(min(c1 sigma_t, s0 - 1), 0),       G_spe = -s1 (eps(x_t, y)   - eps(x_t))     (Eqs. 13-14, despecification)
    s2 = max(min(c2 sigma_t, s0 - s1 - 1), 0),  G_dup = -s2 (eps(x_t, y_N) - eps(x_t))     (Eqs. 15-16, y_N = caption of n0)
    G_sim = c3 sqrt(1 - abar_t) grad_{x_t} sigma_t                                         (Eq. 17, dissimilarity)
    eps  <- eps + 1{sigma_t > lambda_t} (G_spe + G_dup + G_sim)                            (Eq. 10)

and the sampler steps with the new eps. s1 + s2 <= s0 - 1, so the prompt keeps a weight >= 1. Adding +grad sigma to eps
moves x0_hat down the similarity, so G_sim repels from n0.

Hyperparameters (the paper gives no SD values for any of them; all from the official code):
- Similarity: SSCD (sscd_disc_mixup TorchScript, txt2img.py:42), dot product of descriptors of the decoded x0_hat and of
  the nearest training image (txt2img.py:249-252, 303-311). The paper (Sec. 4, C.1) names SSCD the LAION metric.
- Threshold lambda_t = a + (b - a) exp(-c t) (Supp. Eq. 19 form), a = 0.3, b = 0.4, c = 0.005 (ddim.py:270-278,
  asy(t, 0.3, 0.4, 0.005, 0)), t the integer DDPM timestep (981, 961, ..., 1 for 50 steps). 0.40 at t = 0, 0.30 at
  t -> inf; b = 0.4 is below the 0.5 copy threshold, as the paper's -1.5 vs -1.4 for nL2 (Supp. A).
- c1 = 13 = (s0 - 1) / 0.5 (ddim.py:293: g2 = max(min(6.5, 6.5/0.5 sim), 0)), so s1 saturates at sigma = 0.5.
- c2 = (s0 - 1) / 0.3 = 21.67 (see **c2** below).
- c3: no value in the paper; the code uses a time- and sigma-dependent factor (see **c3**). Default c3 = "code".
- CFG s0 = 7.5 (txt2img.py:435 default; also our pipeline).

**Gating: one indicator vs per-term gates.** Eq. 10 gates all three terms with one indicator 1{sigma_t > lambda_t}.
The code does not: G_spe is applied whenever sim > 0, i.e. at every step for every prompt with s1 = min(13 sim, 6.5),
even when sim is far below the threshold (ddim.py:292-293, 325); G_dup is gated by sim > lambda_t AND the existence of
a duplicated caption, and then stays on for 10 steps (the g3_count counter, ddim.py:294-302); G_sim is gated on a second
similarity recomputed after G_spe/G_dup (ddim.py:312, 318, 326-328). Both are implemented (gating=):
- gating="code" (default): the published SD results come from this gating, and with Eq. 10's single gate AMG can stay
  off until the layout is committed (the blurry early x0_hat has low SSCD), i.e. do far less than published. Per step:
  sim1 from the plain CFG eps; if sim1 > 0, s1 = min(13 sim1, 6.5); G_dup if (a caption y_N is known and
  sim1 > lambda_t) or the 10-step hold is running, s2 = max(min(6.5 - s1, (6.5 - s1)/0.3 sim1), 0); then sim2, n0 and
  grad are recomputed from the modified eps with the UNet detached (cond_fn), and G_sim = c3(t, sim2) sqrt(1-abar)
  grad is added if sim2 > lambda_t. Hold (g3_count, ddim.py:294-302): a trigger sets the counter to 10 and it counts
  down every step, so G_dup is on for the trigger step and the 9 after it (re-triggering restarts it). As in the code
  (global dup_caption), y_N once found is kept for the rest of the sample. Note: G_spe lowers the CFG weight at every
  step with sim1 > 0, i.e. essentially always, so the draw is not identical to the unguided one even for
  non-memorized prompts (the seeds and RNG stream still are, so the draws stay paired).
- gating="paper": Eq. 10, one sigma, one gate, all terms; below the threshold the step is exactly the unguided step
  (bit-identical eps).

**One sigma vs sequential recomputation.** The code computes sim1 from the plain CFG eps, applies G_spe/G_dup, then
recomputes x0_hat, n0 and sim2 from the modified eps and uses sim2 for the G_sim gradient, gate and scale (ddim.py:312,
319). Eq. 10 adds three terms computed at the same x_t and sigma_t from the CFG eps (Eq. 12). We follow the paper.

**c2.** The paper says c2 is a constant and gives no value. The code uses g3 = max(min(6.5 - s1, (6.5 - s1)/0.3 sim), 0)
(ddim.py:304), i.e. a sigma-dependent "c2" = (s0 - 1 - s1)/0.3. Whenever the term is active, sim > lambda_t > 0.3, so
the code's s2 = s0 - 1 - s1 exactly. Eq. 16 with the constant c2 = (s0 - 1)/0.3 gives the same s2 for every sigma > 0.3
(c2 sigma > s0 - 1 >= s0 - 1 - s1), so this constant reproduces the code wherever the gate is open. Net effect: whenever
AMG is on and y_N exists, s1 + s2 = s0 - 1 (the whole CFG budget is spent): eps = eps_u + (s0 - s1)(eps_y - eps_u)
- s2 (eps_yN - eps_u). Without y_N, s1 = min(13 sigma, 6.5).

**c3.** Eq. 17 has a constant c3 ("a hyperparameter to control the intensity", Sec. 5.3; "main" and "strong" versions
differ in it, Sec. 6.2) but no value. The code multiplies the gradient by guidance_scale (default 100, txt2img.py:477;
the README command also uses 100) times (sim2 - 0.3) exp((1000 - t)/170) (ddim.py:319, 329), i.e.
c3(t, sigma) = 100 (sigma - 0.3) exp((1000 - t)/170): ~1.1 x 100 (sigma - 0.3) at t = 981, ~357 x 100 (sigma - 0.3) at
t = 1. Not the paper's form, and no value for the paper's form exists. Default c3 = "code" (with the code's detached
gradient path, see **Gradient path**); a float c3 gives the paper's form, which has to be swept, as in amg_paper.py.
Under gating="code" it is evaluated at sim2 as in the code, under gating="paper" at the single sigma_t.

**Caption y_N.** Paper (Eq. 15): y_N is the caption of n0, the nearest neighbour of x0_hat. Code: at every step it
retrieves the 1000 CLIP-nearest LAION-5B images of D(x0_hat) without deduplication and takes the most frequent caption if
it occurs > 20 times (txt2img.py:255-266); otherwise no G_dup. Once found, the caption is kept for the rest of the sample
(global dup_caption, ddim.py:14, 281-284). We follow the paper: y_N = captions[n0] of the bank. dup_caption= overrides it
with a fixed string (to emulate the code's "duplicated caption", counted offline); captions=None disables G_dup.

**Gradient path.** Paper: grad_{x_t} sigma_t with x0_hat = (x_t - sqrt(1 - abar) eps(x_t)) / sqrt(abar) (Eqs. 12, 17),
i.e. through SSCD, the VAE decoder and the UNet (both CFG branches). Code: eps is passed in already computed under
no_grad (cond_fn, txt2img.py:243-246), so the UNet Jacobian is dropped and grad = J_D^T grad_I sigma / sqrt(abar)
(through SSCD and the decoder only). The code's c3 schedule was tuned for that path: with the UNet Jacobian included,
d x0_hat / d x_t = (I - sqrt(1 - abar) J) / sqrt(abar) is much smaller at high t, so the same c3 gives a much weaker
G_sim, and the full path is also far heavier (backward through the UNet, the 512 px decoder and SSCD). Hence
detach_unet=None (default) resolves to True whenever c3 = "code" (and always under gating="code", which is the code's
procedure), and to the paper's full path (False) for a float c3, which then has to be swept.

**SSCD preprocessing.** Paper: silent. Code: the decoder output in [-1, 1] is fed to SSCD unrescaled and unnormalized
after bilinear resizing to 224 (txt2img.py:249-252), while the neighbours are PIL -> Resize(224, 224) -> [0, 1], also
unnormalized (txt2img.py:44-47, 290); the two sides are on different input scales. We use the repo's SSCD evaluation
preprocessing on both sides (src/evaluation/sscd.py: short side 288, ImageNet normalization, L2-normalized 512-d
descriptors); for x0_hat as a differentiable torch version ((x + 1)/2 without clamping, bicubic antialiased resize),
the bank via sscd.descriptors (PIL bicubic on uint8). Forward values therefore differ slightly from the PNG-based score.

**Neighbour search.** Paper/code: n0 is searched in LAION-5B at every step: 1000 CLIP ViT-L/14 neighbours of D(x0_hat)
from the clip-retrieval service (deduplicated, aesthetic weighting 0.5), downloaded, then argmax SSCD (txt2img.py:96-106,
269-305; Supp. D). Supp. D also allows user-specified image URLs that are always included, and restricting to a fixed
set (e.g. the 10k LAION images of Somepalli et al.). We implement the fixed-set mode: the caller passes a Bank of SSCD
descriptors (+ captions) of candidate training images; n0 is the argmax over the bank at every step. Nothing is fetched.

**Sampler and precision.** Paper/code: DDIM eta = 0, 50 steps, autocast fp16 (txt2img.py:466, Sec. 6.1). Ours: the
repo's SD pipeline (DDPM fixed_small, 50 steps, CFG 7.5, fp32, seeded latent and step noise), so the draws are paired
with the unguided and FR draws. AMG only edits eps (the paper: "the framework solely requires updating the epsilon
prediction", Sec. 4, and claims DDPM compatibility, Supp. C.2), so eps is edited and passed to sched.step.

**Code artefact not followed.** AMG is disabled for the first 21 images written to an output folder (base_count > 20,
ddim.py:280, 292) and the counter persists across prompts; looks like debugging leftover.

**Evaluation leakage.** AMG optimizes SSCD against the bank and our evaluation scores SSCD (same model, same
preprocessing) against the reference copy / training image. If the bank contains the evaluation reference (or a near
copy of it), AMG descends the evaluation metric itself; report it, and prefer evaluating it with a second metric.

**Webster/AMG prompts: y_N = y.** For memorized prompts the training caption usually is the prompt, so G_dup points along
the same direction as G_spe; the two together then just lower the prompt weight to 1 (plain conditional eps(x_t, y)).

Ad hoc parts: the threshold form and (0.3, 0.4, 0.005); c1 chosen so s1 saturates at the 0.5 evaluation threshold; c2
effectively "spend the rest of the budget"; c3's (sigma - 0.3) exp((1000 - t)/170) with 100; the > 20 of 1000 caption
rule and 10-step hold; CLIP pre-retrieval for an SSCD nearest neighbour; the geometric "sphere" argument (Fig. 2).

Usage in experiments/sd_memorization/multiprompt_delayed.py (sys.path already has src/ and src/evaluation/):

    from baselines import amg_sd
    unet_fn = lambda xb, t, e: unet(xb.to(dt), t, encoder_hidden_states=e).sample
    encode_fn = lambda c: pipe.encode_prompt(c, device, 1, False)[0]
    bank = amg_sd.bank_from_latents(laion["U"], vae, sscd_model, device, captions=laion["captions"])
    z, log = amg_sd.sample(unet_fn, sched, vae, sscd_model, state["emb"], bank, init_seed=s, noise_seed=n,
                           device=device, encode_fn=encode_fn)          # gating="code", c3="code" (defaults)
    # log: per step sigma (sim1), sim2, gate flags and s1 / s2 / c3; report how often each term is on.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

CFG_SCALE = 7.5                                         # s0
SCHEDULE_A, SCHEDULE_B, SCHEDULE_C = 0.3, 0.4, 0.005    # ddim.py:270-278
C1 = (CFG_SCALE - 1) / 0.5                              # 13, ddim.py:293
C2 = (CFG_SCALE - 1) / 0.3                              # 21.67, equals ddim.py:304 whenever sigma > 0.3
C3_CODE_SCALE, C3_CODE_OFFSET, C3_CODE_TAU = 100.0, 0.3, 170.0   # txt2img.py:477, ddim.py:319
SSCD_SIZE = 288                                         # src/evaluation/sscd.py
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def schedule(t):
    """lambda_t = a + (b - a) exp(-c t) at the integer DDPM timestep t: 0.40 at t = 0, ~0.30 at t = 981."""
    return SCHEDULE_A + (SCHEDULE_B - SCHEDULE_A) * math.exp(-SCHEDULE_C * float(t))


def c3_value(c3, t, sigma):
    """c3 as a float (paper form) or 'code': 100 (sigma - 0.3) exp((1000 - t)/170)."""
    if c3 == "code":
        return C3_CODE_SCALE * (float(sigma) - C3_CODE_OFFSET) * math.exp((1000 - float(t)) / C3_CODE_TAU)
    return float(c3)


@dataclass
class Bank:
    """Candidate training images for n0: desc [M, 512] L2-normalized SSCD descriptors (fp32, on the sampling device),
    captions: list of M strings (or None: no G_dup). emb caches the text embeddings of the captions used as y_N."""
    desc: torch.Tensor
    captions: list = None
    emb: dict = field(default_factory=dict)


def bank_from_images(images, sscd_model, device, captions=None, batch=16):
    """Bank from uint8 HWC arrays or image paths, scored exactly as the SSCD evaluation (src/evaluation/sscd.py)."""
    from evaluation import sscd
    desc = sscd.descriptors(sscd_model, list(images), device, batch).float().to(device)
    assert captions is None or len(captions) == len(desc)
    return Bank(desc, list(captions) if captions is not None else None)


@torch.no_grad()
def bank_from_latents(U, vae, sscd_model, device, captions=None):
    """Bank from SD latents [M, 4, 64, 64] (e.g. cache/neighbors_laion/<key>_nofilt.pt "U"): VAE reconstructions are
    scored, as laion_neighbors.py does (not the original images)."""
    images = []
    for u in U:
        x = ((vae.decode(u[None].to(device).float() / vae.config.scaling_factor).sample + 1) / 2).clamp(0, 1)
        images.append((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8"))
    return bank_from_images(images, sscd_model, device, captions)


def sscd_embed(img, sscd_model):
    """Differentiable SSCD descriptor [B, 512] of decoder outputs img [B, 3, H, W] in [-1, 1] (no clamping)."""
    x = (img + 1) / 2
    h, w = x.shape[-2:]
    size = (SSCD_SIZE, round(w * SSCD_SIZE / h)) if h <= w else (round(h * SSCD_SIZE / w), SSCD_SIZE)
    x = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return F.normalize(sscd_model((x - mean) / std).float(), dim=1)


def similarity(x0, vae, sscd_model, bank, nn_idx=None):
    """sigma_t (Eq. 9) of latent x0 [1, 4, 64, 64] against the bank and the index of n0 (searched without gradient
    unless nn_idx is given). Differentiable in x0 when called under enable_grad."""
    img = vae.decode(x0.float() / vae.config.scaling_factor).sample
    f = sscd_embed(img, sscd_model)[0]
    if nn_idx is None:
        nn_idx = int((bank.desc @ f.detach()).argmax())
    return f @ bank.desc[nn_idx].detach(), nn_idx


def _cfg(unet_fn, x, t, emb, cfg):
    e_u, e_c = unet_fn(torch.cat([x, x]), t, emb).float().chunk(2)   # as multiprompt_delayed.eps
    return e_u, e_c, e_u + cfg * (e_c - e_u)


HOLD_STEPS = 10                                         # g3_count, ddim.py:294-302


def _caption_embedding(bank, y_n, encode_fn, like):
    if y_n not in bank.emb:
        with torch.no_grad():
            bank.emb[y_n] = encode_fn(y_n)
    return bank.emb[y_n].to(like)


def guided_eps_code(x, t, abar_t, unet_fn, emb, vae, sscd_model, bank, state, c3="code", encode_fn=None,
                    dup_caption=None, cfg=CFG_SCALE):
    """One AMG step with the official code's gating (ddim.py:280-330), see the module docstring. state: dict carried
    across the steps of one sample ({"hold": 0, "y_N": None} at the start). UNet detached for the gradient (cond_fn).
    The code's constants 6.5 / 0.5 and 6.5 / 0.3 are written with s0 - 1 = cfg - 1."""
    assert x.shape[0] == 1, "batch size 1, as the official code and our pipeline"
    sq1m, sqa = (1 - abar_t).sqrt(), abar_t.sqrt()
    lam = schedule(t)
    with torch.no_grad():
        e_u, e_c, eps = _cfg(unet_fn, x, t, emb, cfg)
        sim1, nn1 = similarity((x - sq1m * eps) / sqa, vae, sscd_model, bank)
    sim1 = float(sim1)
    info = {"t": int(t), "sigma": sim1, "sim2": None, "lambda": lam, "on": False, "dup_on": False, "sim_on": False,
            "nn": nn1, "s1": 0.0, "s2": 0.0, "c3": 0.0, "y_N": None}
    if sim1 <= 0:
        return eps, info
    if state.get("y_N") is None and encode_fn is not None:     # global dup_caption: kept once found
        y = dup_caption if dup_caption is not None else (bank.captions[nn1] if bank.captions is not None else None)
        if y is not None and sim1 > lam:
            state["y_N"] = y
    y_n = state.get("y_N")
    s1 = max(min((cfg - 1) / 0.5 * sim1, cfg - 1), 0.0)                          # ddim.py:293
    eps_mod = e_u + (cfg - s1) * (e_c - e_u)                                          # G_spe
    trigger = y_n is not None and sim1 > lam
    s2 = 0.0
    if trigger or state.get("hold", 0) > 0:
        state["hold"] = HOLD_STEPS if trigger else state["hold"]
        state["hold"] -= 1                                                            # on for trigger + 9 steps
        s2 = max(min(cfg - 1 - s1, (cfg - 1 - s1) / 0.3 * sim1), 0.0)
        with torch.no_grad():
            e_n = unet_fn(x, t, _caption_embedding(bank, y_n, encode_fn, emb)).float()
        eps_mod = eps_mod + s2 * (e_u - e_n)                                          # G_dup
    x_in = x.detach().requires_grad_(True)
    with torch.enable_grad():                                                         # cond_fn: eps detached
        sig2, nn2 = similarity((x_in - sq1m * eps_mod) / sqa, vae, sscd_model, bank)
        (grad,) = torch.autograd.grad(sig2, x_in)
    sim2 = float(sig2)
    c3_t = 0.0
    if sim2 > lam:                                                                    # G_sim on sim2
        c3_t = c3_value(c3, t, sim2)
        eps_mod = eps_mod + c3_t * sq1m * grad
    info.update(sim2=sim2, on=True, dup_on=s2 > 0, sim_on=sim2 > lam, nn=nn2, s1=s1, s2=s2, c3=c3_t, y_N=y_n)
    return eps_mod.detach(), info


def guided_eps(x, t, abar_t, unet_fn, emb, vae, sscd_model, bank, c3, encode_fn=None, dup_caption=None,
               cfg=CFG_SCALE, c1=C1, c2=C2, detach_unet=None):
    """One AMG step (Eqs. 10-17) for x_t [1, 4, 64, 64] at integer timestep t.

    unet_fn(x [2, ...], t, emb [2, 77, 768]) -> eps; emb = cat([uncond, cond]) (state["emb"] in multiprompt_delayed).
    encode_fn(caption) -> cond embedding [1, 77, 768] for y_N; None disables G_dup. dup_caption: fixed y_N (str) instead
    of captions[n0]. Returns (eps_hat detached, info dict). Gate closed -> eps_hat is the plain CFG eps.
    detach_unet=None: True for c3 = "code" (the schedule was tuned on that gradient path), False for a float c3."""
    if detach_unet is None:
        detach_unet = c3 == "code"
    assert x.shape[0] == 1, "batch size 1, as the official code and our pipeline"
    sq1m, sqa = (1 - abar_t).sqrt(), abar_t.sqrt()
    with torch.no_grad():
        e_u, e_c, eps = _cfg(unet_fn, x, t, emb, cfg)
        sigma, nn = similarity((x - sq1m * eps) / sqa, vae, sscd_model, bank)
    sigma, lam = float(sigma), schedule(t)
    info = {"t": int(t), "sigma": sigma, "lambda": lam, "on": sigma > lam, "nn": nn, "s1": 0.0, "s2": 0.0, "c3": 0.0,
            "y_N": None}
    if not info["on"]:
        return eps, info

    s1 = max(min(c1 * sigma, cfg - 1), 0.0)
    shift = -s1 * (e_c - e_u)                                                         # G_spe, Eqs. 13-14
    y_n = dup_caption if dup_caption is not None else (bank.captions[nn] if bank.captions is not None else None)
    s2 = max(min(c2 * sigma, cfg - s1 - 1), 0.0) if (y_n is not None and encode_fn is not None) else 0.0
    if s2 > 0:                                                                        # G_dup, Eqs. 15-16
        with torch.no_grad():
            e_n = unet_fn(x, t, _caption_embedding(bank, y_n, encode_fn, emb)).float()
        shift = shift - s2 * (e_n - e_u)
    c3_t = c3_value(c3, t, sigma)
    if c3_t != 0:                                                                     # G_sim, Eq. 17
        x_in = x.detach().requires_grad_(True)
        with torch.enable_grad():
            e = eps if detach_unet else _cfg(unet_fn, x_in, t, emb, cfg)[2]
            sig, _ = similarity((x_in - sq1m * e) / sqa, vae, sscd_model, bank, nn_idx=nn)
            (grad,) = torch.autograd.grad(sig, x_in)
        shift = shift + c3_t * sq1m * grad
    info.update(s1=s1, s2=s2, c3=c3_t, y_N=y_n)
    return (eps + shift).detach(), info


def sample(unet_fn, sched, vae, sscd_model, emb, bank, init_seed, noise_seed, device, c3="code", encode_fn=None,
           dup_caption=None, cfg=CFG_SCALE, c1=C1, c2=C2, detach_unet=None, gating="code"):
    """AMG draw with multiprompt_delayed.sample's randomness: fp16 CPU initial latent of init_seed, DDPM step noise from
    a CPU generator seeded with noise_seed. sched: DDPMScheduler(variance_type="fixed_small", clip_sample=False) after
    set_timesteps(50). gating: "code" (default, official procedure) or "paper" (Eq. 10). Returns (z_0 [1, 4, 64, 64],
    per-step info list)."""
    assert gating in ("code", "paper")
    from diffusers.utils.torch_utils import randn_tensor
    vae.requires_grad_(False)
    for p in sscd_model.parameters():
        p.requires_grad_(False)
    x = randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(init_seed),
                     device=torch.device(device), dtype=torch.float16).float()
    gen = torch.Generator("cpu").manual_seed(noise_seed)
    abar = sched.alphas_cumprod.to(device)
    log, state = [], {"hold": 0, "y_N": None}
    for k, t in enumerate(sched.timesteps):
        t = int(t)
        if gating == "code":
            e, info = guided_eps_code(x, t, abar[t], unet_fn, emb, vae, sscd_model, bank, state, c3, encode_fn,
                                      dup_caption, cfg)
        else:
            e, info = guided_eps(x, t, abar[t], unet_fn, emb, vae, sscd_model, bank, c3, encode_fn, dup_caption,
                                 cfg, c1, c2, detach_unet)
        with torch.no_grad():
            x = sched.step(e, t, x, generator=gen).prev_sample
        log.append({"step": k, **info})
    return x, log

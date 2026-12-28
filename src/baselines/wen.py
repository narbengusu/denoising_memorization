"""Wen, Liu, Chen and Lyu, "Detecting, Explaining, and Mitigating Memorization in Diffusion Models", ICLR 2024
(arXiv:2407.21720; code github.com/YuxinWenRick/diffusion_memorization), inference-time mitigation and detection,
for Stable Diffusion v1.4 under classifier-free guidance.

- Text-conditional noise prediction (Sec. 3.1): eps(x_t, e_p) - eps(x_t, e_0), e_0 = embedding of the empty string.
- Detection (Sec. 3.3): d = (1/T) sum_t ||eps(x_t, e_p) - eps(x_t, e_0)||_2 per generation, memorized if d exceeds a
  threshold gamma (the text says "beneath", the method and Fig. 2 say large d = memorized; gamma is never given).
  Table 1 reports d over the 1st step, the first 10 steps and all steps; `detection_metric(d, first)` covers these.
- Mitigation (Sec. 4.2, Eq. 5): L(x_t, e) = ||eps(x_t, e) - eps(x_t, e_0)||_2 is minimised over the prompt embedding
  e (the CLIP text-encoder output, [77, 768]) at the first sampling step only ("t = 0" in the paper = loop index 0 =
  timestep 981 of the 50-step schedule, i.e. at the initial latent x_T), starting from e_p, with early stopping once
  L <= l_target. The perturbed e* then replaces e_p at every step of an ordinary CFG sampler (scale 7.5, same e_0).
- Hyperparameters (Sec. 4.4): Adam, lr = 0.05, at most 10 steps; l_target in {1, ..., 5} (swept, Fig. 4a),
  l_target = 3 for the qualitative Fig. 5 and the README "Ours" command. Defaults here: 0.05, 10, 1.5 (per image, see
  "Norm over a batch" below).

**Optimiser.** The paper says Adam; the code (local_sd_pipeline.py:563) uses torch.optim.AdamW with its default
weight_decay = 0.01, i.e. an extra shrinkage of every embedding entry by lr * 0.01 = 5e-4 per step, including the
frozen BOS position. We follow the paper (Adam, no weight decay).

**Learnable positions** (paper silent; code). local_sd_pipeline.py:569 and :649-651 zero the gradient of position 0
(BOS) and update positions 1..76: the prompt tokens, EOS and all EOS padding positions. We follow the code.

**Early stopping** (paper: "once the loss reaches l_target"; code :640-644). The check is on the loss of the current
embedding, before the update, so at most 10 updates are taken and the loss after the 10th update is never checked;
if L(e_p) <= l_target already, e* = e_p (zero updates) and the draw equals the unmitigated draw. We follow the code.
For logging we additionally evaluate L(e*) once after the loop; this does not change e*.

**Norm over a batch: paper and code differ.** Eq. 5 is the norm for one x_t. The code optimises ONE embedding shared
by the num_images_per_prompt = 4 initial latents (inference_mem.py:242) and takes torch.norm over the whole
[4, 4, 64, 64] tensor (:618), a joint Frobenius norm; its l_target = 3 is therefore on a 4-image norm, roughly
3 / sqrt(4) = 1.5 per image if the four norms are similar. All published mitigation numbers come from that setting.
We keep Eq. 5's per-image norm (one embedding per draw, optimised on that draw's own x_T, so draws stay paired with
our unguided draws) but set the default l_target = 3 / sqrt(4) = 1.5, the per-image equivalent of the published
setting; l_target = 3 per image would stop earlier and make Wen weaker than published. For a batch of B draws each
draw gets its own embedding and its own stopping decision (the Adam steps of the B embeddings are independent, as B
separate runs). Report info["optim"] "reached" and the number of updates: draws with L(e_p) <= l_target get no update.

**Unconditional branch.** The code recomputes eps(x_T, e_0) inside every iteration; it does not depend on e, so we
compute it once (same values up to batching numerics).

**Sampler and precision.** The paper and code use DDIM (50 steps, eta = 0) in bf16 (inference_mem.py:42-58); we run
the repo's SD v1.4 sampler (DDPM fixed_small, 50 steps, CFG 7.5, fp32 UNet). The optimisation sees only the step-0
UNet call (scale_model_input is the identity and the first timestep is 981 for both schedulers), so e* does not
depend on the sampler; only the trajectory after it does. The optimisation uses no random numbers, so the step-noise
generator stream, and hence the pairing with the unguided and FR draws of the same seeds, is unchanged.

**Not implemented.** The training-time mitigation (Sec. 4.3, drop samples with magnitude > tau), the token
significance score (Sec. 4.1) and the code's optional L2 proximity penalty (aug_prompt optim_epsilon / alpha, unused
by every documented command and absent from the paper).

**Setting of the paper's mitigation experiments.** Sec. 4.4 evaluates mitigation on SD v1.4 fine-tuned on 200 LAION
images duplicated 200 times, not on the original SD v1.4 memorized prompts (those are used for detection only), so
l_target = 3 was chosen on a different model.

Usage with the repo's SD v1.4 pipeline (as experiments/sd_memorization/multiprompt_delayed.py):

    cond, uncond = pipe.encode_prompt(prompt, device, 1, True)          # [1, 77, 768] each
    x_T = randn_tensor((1, 4, 64, 64), generator=torch.Generator("cpu").manual_seed(init_seed),
                       device=torch.device(device), dtype=torch.float16).float()
    sched.set_timesteps(50)
    z0, info = wen.sample(unet, sched, x_T, cond, uncond, torch.Generator("cpu").manual_seed(noise_seed))
    info["d"]          # [B, 50] per-step ||eps_c - eps_u|| along the mitigated trajectory
    info["optim"]      # per-iteration losses, number of updates, whether l_target was reached
    wen.detection_metric(wen.sample(..., mitigate=False)[1]["d"], first=1)   # detection on the original prompt
"""
import torch

LR, ITERS, TARGET_LOSS, CFG = 0.05, 10, 1.5, 7.5   # 1.5 = code's joint 4-image l_target 3 / sqrt(4)


def text_cond_norm(e_uncond, e_cond):
    """||eps(x_t, e) - eps(x_t, e_0)||_2 per sample (Eq. 5 and the summand of the detection metric), [B]."""
    return (e_cond - e_uncond).flatten(1).norm(dim=1)


def detection_metric(d, first=None):
    """Sec. 3.3: mean of the per-step magnitudes d [B, T] over the first `first` steps (None = all T), [B]."""
    return d[:, :first].mean(1) if first else d.mean(1)


def optimize_prompt_embedding(unet, x_T, t, cond, uncond, lr=LR, iters=ITERS, target_loss=TARGET_LOSS):
    """Sec. 4.2: e* minimising Eq. 5 at (x_T, t) from cond, with early stopping at target_loss.

    x_T [B, 4, 64, 64]; cond [1 or B, 77, 768] (e_p); uncond [1, 77, 768] (e_0); t is the first sampler timestep.
    Returns (e* [B, 77, 768], log) with log = {"loss": [iters checked] x [B] losses before each update,
    "n_updates": [B], "reached": [B] bool, "final_loss": [B] loss at e*}."""
    B, dt = x_T.shape[0], unet.dtype
    x = x_T.to(dt)
    with torch.no_grad():
        e_u = unet(x, t, encoder_hidden_states=uncond.to(dt).expand(B, -1, -1)).sample.float()
    e = cond.detach().to(dt).expand(B, -1, -1).clone().requires_grad_(True)
    opt = torch.optim.Adam([e], lr=lr)
    frozen = torch.zeros_like(e.detach())
    done = torch.zeros(B, dtype=torch.bool, device=x.device)
    n_updates = torch.zeros(B, dtype=torch.long, device=x.device)
    losses = []
    for _ in range(iters):
        with torch.enable_grad():
            L = text_cond_norm(e_u, unet(x, t, encoder_hidden_states=e).sample.float())
            losses.append(L.detach().cpu())
            hit = (L.detach() <= target_loss) & ~done        # check before the update (code :640-644)
            frozen[hit] = e.detach()[hit]
            done |= hit
            if done.all():
                break
            (grad,) = torch.autograd.grad((L * ~done).sum(), e)
        grad[:, 0] = 0                                        # BOS position frozen (code :649-651)
        e.grad = grad
        opt.step()
        opt.zero_grad(set_to_none=True)
        n_updates += (~done).long()
    e_star = torch.where(done[:, None, None], frozen, e.detach())
    with torch.no_grad():
        final = text_cond_norm(e_u, unet(x, t, encoder_hidden_states=e_star).sample.float())
    return e_star, {"loss": losses, "n_updates": n_updates.cpu(), "reached": done.cpu(), "final_loss": final.cpu()}


@torch.no_grad()
def sample(unet, scheduler, x_T, cond, uncond, generator, cfg=CFG, mitigate=True,
           lr=LR, iters=ITERS, target_loss=TARGET_LOSS):
    """CFG sampling over scheduler.timesteps (set_timesteps already called) from x_T, with e_p replaced by e* if
    mitigate. generator drives the scheduler's step noise (DDPM), as the repo's unguided/FR draws.
    Returns (z_0 [B, 4, 64, 64], info) with info["d"] [B, T] the per-step text-conditional magnitudes of the sampled
    trajectory and info["optim"] the optimisation log (None if not mitigate)."""
    dt, B = unet.dtype, x_T.shape[0]
    timesteps = scheduler.timesteps
    optim = None
    if mitigate:
        cond, optim = optimize_prompt_embedding(unet, x_T, timesteps[0], cond, uncond, lr, iters, target_loss)
    emb = torch.cat([uncond.to(dt).expand(B, -1, -1), cond.to(dt).expand(B, -1, -1)])
    x, d = x_T, []
    for t in timesteps:
        x_in = scheduler.scale_model_input(torch.cat([x, x]), t).to(dt)
        e_u, e_c = unet(x_in, t, encoder_hidden_states=emb).sample.float().chunk(2)
        d.append(text_cond_norm(e_u, e_c))
        x = scheduler.step(e_u + cfg * (e_c - e_u), t, x, generator=generator).prev_sample
    return x, {"d": torch.stack(d, 1).cpu(), "optim": optim, "e_star": cond.detach().cpu() if mitigate else None}

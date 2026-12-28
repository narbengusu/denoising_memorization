"""Cross-attention mitigation and detection of Ren, Li, Zeng, Xu, Lyu, Xing and Tang ("Unveiling and Mitigating
Memorization in Text-to-image Diffusion Models through Cross Attention", ECCV 2024, arXiv:2403.11052) as an SD v1.4
memorization baseline. Inference-time only; the training-time mitigation (Sec. 5.3) is not implemented.

Tokens (Sec. 3.3). The CLIP prompt "<begin> p_1 .. p_n <end> <pad> .. <pad>" (N = 77) has a beginning token (index 0,
no prompt information since the text encoder is causal), prompt tokens (1 .. L-2) and "summary tokens" (<end> and all
<pad>, indices L-1 .. N-1), where L = n + 2 is the unpadded tokenized length incl. <begin> and <end>. For the SD v1.4
tokenizer <pad> is the <end> token, so the summary tokens are all copies of <end> at different positions.

Mitigation (Sec. 5.2). With s = (s_1, .., s_N) the softmax logits q k^T / sqrt(d) of one query position in one head
of a cross-attention layer, replace them by (Eq. 10)

    s' = (C s_1, s_2, .., s_{N-S}, -inf, .., -inf),     S = number of summary tokens,

i.e. multiply the beginning-token logit by C (Eq. 8) and mask out the summary tokens. Applied as a diffusers attention
processor on every cross-attention layer (attn2) of the UNet, at every sampler step; self-attention is untouched.
No detection gate: the paper's Remark after Eq. 10 says detecting before mitigating is unnecessary, and the official
script mitigates every prompt.

Detection (Sec. 4.1, 5.1). abar_i = attention on token i averaged over query positions ("hidden dimensions"), heads
and layers, of the conditional branch. E_t = sum_i -abar_i log abar_i over all N tokens (Eq. 5);
E_t^summary = the same sum over the summary tokens only. Two scores, higher = memorized:
    D = mean_{last T_D steps} E_t - mean_{last T_D steps} |E_t^summary - E_T^summary|    (Eq. 6), T_D = T / 5,
    E^l_{t=T} = Eq. 5 at the first sampler step, on layer l only (Eq. 7), l = 4 (Sec. 6.2, "for all the detection").
Layers are counted in forward order: 6 down, 1 mid, 9 up cross-attention layers (16 in SD v1.4), so l = 4 is
down_blocks.1.attentions.1 (the official code's 0-based index 3 of the same order).

Hyperparameters.
- C = 1.25: Sec. 6.4 / Fig. 7f ("our method"), and the official mitigation command (local_cmd_inference_time_mitigation.sh,
  --c1 1.25). Fig. 6a sweeps C in [1.1, 1.25]; Fig. 7e shows C = 2 removes identity information.
- Layers: all 16 cross-attention layers (paper: "the cross attention"; code: every attn2 processor receives miti_mem).
- Steps: all sampler steps (paper silent; code: always on, a step gate `step_counter < 30` is commented out in
  MemAttn.py:486-489).
- T_D = T / 5 = 10 of 50 steps (Sec. 5.1); l = 4 (Sec. 6.2); natural log (code: np.log in detect.py:39).

**Which branch is rescaled (paper silent, code followed).** MemAttn refactored_attention_processor.py:1198 scales the
logit only on batch rows 1::2, i.e. the conditional row of the [uncond, cond] CFG batch; the unconditional branch keeps
its own beginning-token logit. We scale the conditional rows only. (The code's 1::2 is the conditional half only for a
batch of one prompt and one image, which is what text2img.py runs; we index the conditional half explicitly.)

**Which branch is masked (paper silent, code followed).** refactored_attention_processor.py:1248-1257 builds one mask
from the conditional prompt's length and repeats it over both CFG rows (`.repeat(2, 8, ...)`), so the unconditional
branch (empty prompt) is masked at the same token indices. We do the same (mask_uncond=True). Masking the empty
prompt's own summary tokens instead would leave only <begin> to the unconditional branch.

**Is <end> masked? Paper and code differ; we default to the code.** Sec. 3.3 defines the summary tokens as <end> and
<pad>, Eq. 10 masks all S of them, and the detection code itself counts <end> as a summary token (detect.py:61 slices
from length - 1). The official mitigation keeps <end>: with the command's flags (no --mask_length_minis1) it keeps
indices 0 .. L-1 (refactored_attention_processor.py:1250-1255) and masks only <pad>; --mask_length_minis1 gives the
paper's mask. C = 1.25 and all published numbers come from the official run, so we default to it (mask_end=False,
keep 0 .. L-1); mask_end=True gives the paper's stronger mask (keep 0 .. L-2) as a variant.

**Detection D: absolute value (paper) vs signed difference (code); we follow the paper.** detect.py:85 adds
mean_t E_t^summary - E_T^summary (no |.|, plus sign); Eq. 6 subtracts mean_t |E_t^summary - E_T^summary|. They agree
whenever E_t^summary <= E_T^summary on the last T_D steps (the summary attention decays, Finding 2) and differ otherwise.

**Layer averaging (paper ambiguous, code followed).** abar averages each layer's per-pixel mean with equal weight per
layer (read_results.py merge_small), not per pixel (layers have 4096 / 1024 / 256 / 64 query positions).

**Recorded attention.** Detection is defined on an unmitigated generation. AttentionRecorder records whatever the
processor computes; for detection install with C = 1, mask_summary=False (then the output equals SDPA up to rounding).
Other code differences that do not change the method: the official script uses DDIM, fp16 and hard-codes 77 tokens,
8 heads and a batch of 2; we run in our DDPM fp32 sampler with any batch.

Heuristic content (not derived from a model of memorization): the choice of the beginning token as the "sink" whose
logit is amplified; the multiplicative form C s_1, which raises the <begin> weight only if s_1 > 0 (Eq. 9 has the
factor s_1) and lowers it otherwise; C itself (picked visually, Fig. 7); masking all summary tokens regardless of the
prompt; applying it at every layer and step; the detection layer l = 4 and window T_D = T/5 picked from Fig. 3/5 on
the same Webster prompt set that is used for evaluation; the |.| term in D with an entropy substituted for a sum
("otherwise it becomes a negligible term", Sec. 5.1).

Usage with our SD v1.4 sampler (multiprompt_delayed.py: eps() feeds cat([x, x]) with emb = cat([uncond, cond])):

    from baselines import ren
    L = ren.prompt_length(pipe.tokenizer, prompt)
    with ren.mitigate(unet, L):                     # C = 1.25, summary tokens masked
        z = sample(init_seed, noise_seed)           # plain CFG DDPM, same seeds as the unguided / FR draws

    rec = ren.AttentionRecorder()
    with ren.mitigate(unet, L, C=1.0, mask_summary=False, recorder=rec):
        z = sample(init_seed, noise_seed)           # unmitigated draw, attention recorded
    score_D, score_E = ren.detect_D(rec, L), ren.detect_E(rec)
"""
import contextlib
import re

import torch

C = 1.25          # Sec. 6.4 / Fig. 7f; official --c1 1.25
LAYER_E = 4       # Eq. 7 layer, 1-based in forward order (Sec. 6.2)
TD_FRACTION = 0.2 # T_D = T / 5 (Sec. 5.1)


def prompt_length(tokenizer, prompt):
    """L = unpadded tokenized length incl. <begin> and <end> (truncated at 77), as MemAttn.py:128-138."""
    return len(tokenizer(prompt, max_length=tokenizer.model_max_length, truncation=True).input_ids)


def keep_mask(lengths, n_tokens, mask_end=False, device=None):
    """[B, N] bool, True on tokens kept by Eq. 10: indices < L - 1 (mask_end, paper) or < L (official default)."""
    lengths = torch.as_tensor(lengths, device=device).reshape(-1, 1)
    keep_to = lengths - 1 if mask_end else lengths
    return torch.arange(n_tokens, device=device)[None] < keep_to


def _layer_order(name):
    """Forward order of a UNet attention-processor name: down blocks, mid block, up blocks."""
    group = 0 if name.startswith("down_blocks") else 1 if name.startswith("mid_block") else 2
    return (group, *[int(i) for i in re.findall(r"\.(\d+)\.", "." + name)])


class AttentionRecorder:
    """Per cross-attention layer, per UNet call: conditional-branch attention averaged over query positions [B, heads, N]."""

    def __init__(self):
        self.records = {}

    def add(self, name, probs):
        self.records.setdefault(name, []).append(probs.detach().float().cpu())

    def layers(self):
        return sorted(self.records, key=_layer_order)

    def stacked(self):
        """[T_calls, n_layers, B, heads, N]; T_calls = number of UNet calls (sampler steps)."""
        return torch.stack([torch.stack(self.records[n]) for n in self.layers()], dim=1)


class RenCrossAttnProcessor:
    """Cross-attention with Eq. 10 logits; mirrors diffusers 0.42 AttnProcessor2_0 otherwise (self-attention unused).

    lengths: L per conditional row (int or sequence). The batch is [uncond rows, cond rows] (cfg=True) as in diffusers
    and our eps(); with cfg=False every row is conditional."""

    def __init__(self, lengths, C=C, mask_summary=True, mask_end=False, mask_uncond=True, cfg=True,
                 recorder=None, name=None):
        self.lengths, self.C, self.mask_summary, self.mask_end = lengths, C, mask_summary, mask_end
        self.mask_uncond, self.cfg, self.recorder, self.name = mask_uncond, cfg, recorder, name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        assert encoder_hidden_states is not None, "RenCrossAttnProcessor is for cross-attention (attn2) only"
        assert attention_mask is None, "SD v1.4 cross-attention has no attention mask"
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        batch_size = hidden_states.shape[0]
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key, value = attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        logits = (query @ key.transpose(-1, -2)).float() * attn.scale       # [B, heads, Q, N]
        n_tokens = logits.shape[-1]
        n_cond = batch_size // 2 if self.cfg else batch_size
        cond = slice(batch_size - n_cond, batch_size)
        if self.C != 1.0:                                                   # Eq. 8, conditional rows only (code)
            logits[cond, :, :, 0] = logits[cond, :, :, 0] * self.C
        if self.mask_summary:                                               # Eq. 10
            lengths = torch.as_tensor(self.lengths).reshape(-1).expand(n_cond)
            keep = keep_mask(lengths, n_tokens, self.mask_end, logits.device)        # [n_cond, N]
            if self.cfg:
                keep_u = keep if self.mask_uncond else torch.ones_like(keep)
                keep = torch.cat([keep_u, keep])
            logits = logits.masked_fill(~keep[:, None, None, :], float("-inf"))
        probs = logits.softmax(-1)
        if self.recorder is not None:
            self.recorder.add(self.name, probs[cond].mean(2))
        hidden_states = (probs.to(value.dtype) @ value).transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)

        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def install(unet, lengths, C=C, mask_summary=True, mask_end=False, mask_uncond=True, cfg=True, recorder=None):
    """Replace every cross-attention (attn2) processor; returns the previous processors for restore()."""
    original = dict(unet.attn_processors)
    new = {name: (RenCrossAttnProcessor(lengths, C, mask_summary, mask_end, mask_uncond, cfg, recorder, name)
                  if ".attn2." in name else proc) for name, proc in original.items()}
    assert any(".attn2." in n for n in new), "no cross-attention layers found"
    unet.set_attn_processor(new)          # set_attn_processor pops from the dict it is given
    return original


def restore(unet, original):
    unet.set_attn_processor(dict(original))


@contextlib.contextmanager
def mitigate(unet, lengths, **kw):
    """Context manager: install(unet, lengths, **kw) on entry, restore on exit (also on error)."""
    original = install(unet, lengths, **kw)
    try:
        yield
    finally:
        restore(unet, original)


def _entropy(p):
    return -torch.special.xlogy(p, p).sum(-1)


def mean_attention(recorder, layer=None):
    """abar [T_calls, B, N]: averaged over heads and layers (equal weight), or over heads of one 1-based layer."""
    A = recorder.stacked()                                 # [T, layers, B, heads, N]
    A = A[:, layer - 1:layer] if layer is not None else A
    return A.mean(dim=(1, 3))


def entropy_per_step(recorder, layer=None):
    """E_t (Eq. 5) per sampler call, [T_calls, B]."""
    return _entropy(mean_attention(recorder, layer))


def summary_entropy_per_step(recorder, lengths):
    """E_t^summary: Eq. 5 restricted to the summary tokens (indices >= L - 1), [T_calls, B]."""
    abar = mean_attention(recorder)
    summary = ~keep_mask(torch.as_tensor(lengths).reshape(-1).expand(abar.shape[1]), abar.shape[-1], True)
    return -(torch.special.xlogy(abar, abar) * summary[None]).sum(-1)


def detect_D(recorder, lengths, td=None):
    """Eq. 6 per conditional row [B]; recorder from one full unmitigated generation (call 0 = first step, t = T)."""
    E, Es = entropy_per_step(recorder), summary_entropy_per_step(recorder, lengths)
    td = td or max(1, round(TD_FRACTION * E.shape[0]))
    return E[-td:].mean(0) - (Es[-td:] - Es[0]).abs().mean(0)


def detect_E(recorder, layer=LAYER_E):
    """Eq. 7 per conditional row [B]: entropy of layer `layer` (1-based, forward order) at the first step."""
    return entropy_per_step(recorder, layer)[0]

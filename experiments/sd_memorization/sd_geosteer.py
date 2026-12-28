"""GeoSteer-DM draws on SD v1.4 (DDPM fixed_small, CFG), used by baselines_multiprompt.py.

GeoSteer-DM (src/baselines/geosteer.py; arXiv:2611.01775, Sec. 4.3, App. C.4-C.5, Eq. 22, 28, 29), SD recipe:
- guidance residual g = eps_c - eps_u; v = leading right singular vector of J_g = d g / d x at the current state
  (power iteration: 5 iterations at the first steered step from a Gaussian start, 2 warm-started from the previous
  step's v after; J v by central difference with h = 0.3, J^T u by autograd);
- g_geo = a [g + (rho - 1) (v . g) v], a = 0.7, rho = -1, K = 1; eps = eps_u + CFG g_geo (the unconditional part is
  untouched; the anchor transition is the unconditional one, so delta_n = c_t CFG g and steering delta_n = steering g);
- active on every step (the paper steers DDIM indices 0-17; here all 50, by design of the comparison).
"""
import torch

from baselines import geosteer as gs

GEO_A, GEO_RHO = 0.7, -1.0


def _cfg(unet, x, t, emb, dt):
    e_u, e_c = unet(torch.cat([x, x]).to(dt), t, encoder_hidden_states=emb).sample.float().chunk(2)
    return e_u, e_c


def geosteer_draw(unet, sched, x, noise_seed, emb, dir_seed, cfg=7.5, a=GEO_A, rho=GEO_RHO, active=None,
                  dt=torch.float32):
    """Final latent and per-step log. active: set of step indices to steer (None = all). dir_seed seeds the Gaussian
    start of the first power iteration (CPU generator)."""
    gen, dirs, v, log = torch.Generator("cpu").manual_seed(noise_seed), torch.Generator("cpu").manual_seed(dir_seed), None, []
    for i, t in enumerate(int(t) for t in sched.timesteps):
        if active is None or i in active:
            def g_fn(yf, t=t):
                e_u, e_c = _cfg(unet, yf.view_as(x), t, emb, dt)
                return (e_c - e_u).flatten(1)
            v = gs.power_right_singular(g_fn, x.flatten(1), v, gs.POWER_ITERS if v is None else gs.WARM_ITERS,
                                        h=gs.H, generator=dirs)
            with torch.no_grad():
                e_u, e_c = _cfg(unet, x, t, emb, dt)
                g = (e_c - e_u).flatten(1)
                g_geo = gs.steer_along(g, v, a, rho)
                e = e_u + cfg * g_geo.view_as(x)
                log.append({"step": i, "t": t, "g_norm": float(g.norm()),
                            "cos_v_g": float((v * g).sum() / g.norm().clamp_min(1e-12))})
        else:
            with torch.no_grad():
                e_u, e_c = _cfg(unet, x, t, emb, dt)
                e = e_u + cfg * (e_c - e_u)
        with torch.no_grad():
            x = sched.step(e, t, x, generator=gen).prev_sample
    return x, log

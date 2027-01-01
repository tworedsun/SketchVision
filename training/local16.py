"""Pure-noise local photo supervision. Paired photo is a descriptor target only."""

import base16 as R
from base16 import torch, F, e, d, predict, SD, zero
from continuous import local_loss as aligned_loss, photo_view
from scas_policy import PREFIXES
from dynamic import solver


def dense_repr(img):
    x = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", torch.bfloat16):
        return d.forward_features(x)[:, 1:].float()


def image(z):
    with torch.autocast("cuda", torch.bfloat16):
        y = e.vae.decode(z / e.vae.config.scaling_factor, return_dict=False)[0].float()
    return (y * 0.5 + 0.5).clamp(0, 1)


def sample_start(g, l, eps, k):
    with torch.no_grad():
        n = len(g)
        sched = solver("karras_cfg5", SD + "/scheduler")
        sched.set_timesteps(20, device="cuda")
        z = eps * sched.init_noise_sigma
        ctx = torch.cat([e.neg[:n], e.style.expand(n, -1, -1)])
        g2 = torch.cat([zero(g), g])
        l2 = torch.cat([zero(l), l])
        for t in sched.timesteps[:k]:
            x = sched.scale_model_input(z.repeat(2, 1, 1, 1), t)
            u, h = predict(e.net, e.route, x, t, ctx, g2, l2, R.m.scales()).chunk(2)
            z = sched.step(u + 3 * (h - u), t, z, return_dict=False)[0]
        tv = sched.timesteps[k]
        sig = sched.sigmas[k].to(z.device)
        x = sched.scale_model_input(z, tv)
        if sched.step_index is None:
            sched._init_step_index(tv)
        assert sched.step_index == k
        return z, x, tv, sig, sched


def pred_local(x, t, g, l):
    gg, gl = R.m.scales()
    return predict(e.net, e.route, x, t, e.style.expand(len(g), -1, -1), g.detach(), l, (gg.detach(), gl))


def local_loss(a, eps, idx):
    with torch.no_grad():
        g = R.m.glob(a["c"])
    l = R.fused(a["p"], a["h"])
    k = PREFIXES[idx]
    z, x, t, sig, sched = sample_start(g, l, eps, k)
    y = pred_local(x, t, g, l)
    clean = sched.convert_model_output(y, sample=z)
    with torch.no_grad():
        alt = (z - sig / (sig.square() + 1).sqrt() * y) * (sig.square() + 1).sqrt()
        assert (clean - alt).abs().max() < 6.0e-5 and torch.isfinite(clean).all()
    rgb = image(clean)
    fp = dense_repr(rgb)
    with torch.no_grad():
        view = torch.cat([photo_view(p[None].float()/255,v)
                          for p,v in zip(a["photo"],a["vertices"])])
        target = R.df(d, view*255)
    assert fp.requires_grad and not target.requires_grad
    # Per-dataset means use raw weights. Recombine by compensated mass
    # so the effective denominator spans all four images.
    mass = a["loss_weight"].reshape(2, -1).sum(1)
    parts = [aligned_loss(fp[s], target[s], a["weight"][s])
             for s in (slice(0, 2), slice(2, 4))]
    photo = (mass * torch.stack(parts)).sum() / mass.sum().clamp_min(1e-6)
    with torch.no_grad():
        q = dict(photo=photo.item(), k=k, z0_rms=clean.square().mean().sqrt().item())
    return photo, q

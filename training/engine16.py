"""One update. Global text gradients and local supervision act on separate parameter groups."""

import math
import base16 as R
from base16 import torch, predict

from local16 import local_loss
from scas_policy import budget, phase


def norm(grads):
    return torch.stack([v.detach().float().square().sum() for v in grads]).sum().sqrt()


def lr(j):
    return (
        8.0e-5 * j / 700
        if j <= 700
        else 6.4e-6 + (8e-5 - 6.4e-6) * 0.5 * (1 + math.cos(math.pi * (j - 700) / 29300))
    )


def gradient_scale(base, size, ratio, cap):
    raw = ratio * base / size.clamp_min(1.0e-12)
    return raw.clamp_max(1.0) if cap else raw


def add_extra(group, extra, ratio, cap):
    base = norm([p.grad for p in group])
    size = norm(extra)
    dot = sum((p.grad * e).sum() for p, e in zip(group, extra))
    cosine = dot / (size * base).clamp_min(1.0e-16)
    mult = gradient_scale(base, size, ratio, cap)
    for p, y in zip(group, extra):
        p.grad.add_(y * mult)
    return [float(a) for a in (base, size, cosine, size * mult / base.clamp_min(1.0e-12))]


def advance(state, data, j, scas):
    m, proj, opt = state
    R.activate(m, proj)
    lp, gp = R.lp, R.gp
    bridge = list(R.e.route.bridge.parameters())
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = lr(j)
    a, b, ep, teacher, _ = data
    main = 0.0
    for start in (0, 4, 8):
        i = slice(start, start + 4)
        g = m.glob(a["c"][i])
        l = R.fused(a["p"][i], a["h"][i])
        y = R.pred(a["x"][i], a["t"][i], g, l)
        loss = ((y - a["eps"][i]).square() * a["wt"][i]).mean() / 3
        main += loss.detach().item()
        loss.backward()
    assert all(p.grad is not None for p in gp + lp)
    assert all(p.grad is not None for p in bridge)
    row = dict(main=main, step=j, lr=lr(j), bridge_grad=float(norm([p.grad for p in bridge])))
    if j <= 4:
        before = [p.grad.clone() for p in bridge]
    nt = sum(len(ix) for ix, _ in teacher)
    if nt:
        accum = [torch.zeros_like(p) for p in gp]
        sv = 0.0
        for ix, target in teacher:
            gg, gl = m.scales()
            n = len(ix)
            value = predict(
                R.e.net,
                R.e.route,
                a["x"][ix],
                a["t"][ix],
                R.e.style.expand(n, -1, -1),
                m.glob(a["c"][ix]),
                torch.zeros(n, 256, 768, device="cuda"),
                (gg, gl.detach()),
            )
            ls = (value - target).square().mean() * (n / nt)
            sv += ls.detach().item()
            if j <= 4:
                assert all(
                    x is None for x in torch.autograd.grad(ls, lp, allow_unused=True, retain_graph=True)
                )
            for t, s in zip(accum, torch.autograd.grad(ls, gp)):
                t.add_(s)
        row.update(sc=add_extra(gp, accum, 0.4, True), sc_loss=sv)
    if scas and b["weight"].sum() > 0:
        extra, aux = local_loss(b, ep, phase(j))
        if j <= 704:
            assert all(
                x is None for x in torch.autograd.grad(extra, gp, allow_unused=True, retain_graph=True)
            )
        grads = torch.autograd.grad(extra, lp)
        rho, limit = budget(b["weight"], b["ink"], b["rho_ref"])
        base, size, cosine, ratio = add_extra(lp, grads, limit, True)
        row.update(scas=float(extra.detach()), local_ratio=ratio, local_norm=size,
                   local_main_norm=base, local_cos=cosine, local_limit=float(limit),
                   reliability=float(rho), **aux)
        assert 0 <= ratio <= row["local_limit"] + 1e-6 <= .200002
    elif scas:
        row["empty_match"]=True
    if j <= 4:
        assert all(torch.equal(p.grad,t) for p,t in zip(bridge,before))
    if j <= 4 or j == 702 or j % 100 == 0:
        assert all(
            p.grad is None for net in [R.e.net, R.e.vae, R.e.encoder, R.v, R.d] for p in net.parameters()
        )
        assert not m.mean.requires_grad and m.mean.norm() > 0
    row["gn"] = torch.nn.utils.clip_grad_norm_(lp + gp + list(R.e.route.bridge.parameters()), 1.0, error_if_nonfinite=True).item()
    opt.step()
    return row

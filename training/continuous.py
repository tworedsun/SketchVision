"""Sketch-coordinate targets for GLR. One pair, no learned matcher. Coordinates are (x,y) in 16-grid units."""
import torch
import torch.nn.functional as F


def grid(n, device):
    t = torch.arange(n, device=device, dtype=torch.float32)
    return torch.stack(torch.meshgrid(t, t, indexing="xy"), -1)


def norm(x):
    return F.normalize(x.float(), dim=-1)


@torch.no_grad()
def anchors(s, p, ink):
    """s: [256,C], p: [961,C] at half-patch spacing. ink: [256]."""
    device = s.device
    x = grid(16, device).view(-1, 2) + .5
    y = grid(31, device).view(-1, 2) / 2 + .5
    sim = norm(s) @ norm(p).T
    sim -= sim.mean(1, keepdim=True)
    sim -= sim.mean(0, keepdim=True)
    sim /= sim.square().mean().sqrt().clamp_min(1e-6)

    # Aggregate evidence for the same offset in adjacent stroke-bearing cells.
    offsets = (grid(13, device).view(-1, 2) - 6) / 2
    loc = ((x[:, None] + offsets - .5) * 2).long()
    ok = ((loc >= 0) & (loc < 31)).all(-1) & ink[:, None]
    col = (loc[..., 1] * 31 + loc[..., 0]).clamp(0, 960)
    score = sim.gather(1, col)

    def pool(a, k):
        data = a.T.reshape(1, -1, 16, 16)
        return F.avg_pool2d(data, k, 1, k//2, divisor_override=1).flatten(2)[0].T

    total = score.clone()
    for k in (3, 5):
        total += pool(score * ok, k) / pool(ok.float(), k).clamp_min(1)
    total = total / 3 - .08 * offsets.square().sum(-1)
    logits = torch.full_like(sim, -1e4)
    rows = torch.arange(len(x), device=device)[:, None].expand_as(col)
    logits[rows[ok], col[ok]] = total[ok] / .35

    # Retain one local mode. A different plausible object reduces its mass.
    prob = logits.softmax(1) * ink[:, None]
    peak = y[prob.argmax(1)]
    local = (y[None] - peak[:, None]).abs().amax(-1) <= .5
    weights = prob * local
    mass = weights.sum(1)
    target = (weights @ y) / mass[:, None].clamp_min(1e-8)
    # A position-only distribution is not visual evidence. Competing strokes
    # share each photo candidate's reverse probability, even when adjacent.
    prior = (-.08 * offsets.square().sum(-1) / .35).expand_as(score)
    prior = prior.masked_fill(~ok, -1e4).softmax(1)
    baseline = (prior * local.gather(1, col) * ok).sum(1)
    excess = ((mass - baseline) / (1 - baseline).clamp_min(1e-6)).clamp(0, 1)
    reverse = logits.softmax(0)
    confidence = excess * (weights * reverse).sum(1) / mass.clamp_min(1e-8)
    confidence = confidence.masked_fill(excess < 1e-5, 0)
    return x, target - x, confidence


@torch.no_grad()
def geometry(s, p, ink):
    """Fit shared vertices, suppress unreliable or folded quadrilaterals."""
    return mesh(*anchors(s, p, ink))


@torch.no_grad()
def mesh(x, shift, conf):
    verts = grid(17, x.device).view(-1, 2)
    dist2 = (verts[:, None] - x[None]).square().sum(-1)
    w = (-dist2/2).exp() * conf[None] * (dist2 <= 6.25)
    flow = ((w @ shift) / w.sum(1, keepdim=True).clamp_min(.05)).view(17,17,2)
    v = verts.view(17,17,2) + flow
    tl, tr, bl, br = v[:-1,:-1], v[:-1,1:], v[1:,:-1], v[1:,1:]
    boxes = torch.stack([tl,tr,bl,br],2).reshape(256,4,2)
    # A bilinear cell has an affine determinant: its extrema occur at corners.
    dx = torch.stack([tr-tl,br-bl],2)[:,:,:,None]
    dy = torch.stack([bl-tl,br-tr],2)[:,:,None,:]
    area = (dx[...,0]*dy[...,1]-dx[...,1]*dy[...,0]).view(256,4)
    valid = ((boxes >= 0) & (boxes <= 16)).all((1,2))
    valid &= ((area >= .4) & (area <= 2.5)).all(1)
    err = (boxes.mean(1) - x - shift).square().sum(-1)
    return v, conf * valid * (-err/.5).exp()


@torch.no_grad()
def photo_view(photo, vertices):
    """Sample the full photo before tokenization. Input [1,3,H,W] in [0,1]."""
    # 449 edge samples define 448 sample centers.
    edges = F.interpolate(vertices.permute(2,0,1)[None], size=449,
                          mode="bilinear", align_corners=True)
    centers = F.avg_pool2d(edges, 2, 1).permute(0,2,3,1)
    rgb = F.grid_sample(photo.float(), centers / 8 - 1,
                        padding_mode="border", align_corners=False)
    return F.avg_pool2d(rgb, 2)


def local_loss(g, target, weight):
    """[B,256,C] descriptors. Mean-center within each image; weight across the batch."""
    w = weight.detach().float()
    a = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    x, y = norm(g), norm(target.detach())

    def center(z):
        return norm(z - (a[...,None]*z).sum(1, keepdim=True))

    sim = .7*(x*y).sum(-1) + .3*(center(x)*center(y)).sum(-1)
    return (w*(1-sim)).sum() / w.sum().clamp_min(1e-6)


@torch.no_grad()
def aux_scale(main_norm, aux_norm, weight, ink):
    """Scale before combining the two local parameter gradients. Skip an empty batch."""
    rho = weight.sum() / ink.float().sum().clamp_min(1)
    return rho * (.6 * main_norm / aux_norm.clamp_min(1e-12)).clamp_max(1)

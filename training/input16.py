"""Paired, unedited training inputs with synchronized horizontal augmentation."""

import base16 as R
from base16 import torch, F
from PIL import ImageOps
import random
import re, hashlib, json
from data12 import extract, pix
from data14 import pair
from audited import records, teacher_caption, CAPTION_INDEX

groups = [[], []]
tr = list(records("train"))
for row in tr:
    groups[int(row["dataset"] == "sfsd")].append(row)
assert list(map(len, groups)) == [9024, 8412] and len(CAPTION_INDEX) == 424
# Non-spatial uses of left/right. One revised string no longer contains either word.
non_direction = set(
    "77_000000360262 99_000000411615 74_000000473942 sf_000000263993 sf_000000380983 sf_000000381213 sf_000000417891".split()
)


def caption(r, flip):
    s = teacher_caption(r).strip().lower().rstrip(". ")
    if flip and r["sample_id"] not in non_direction:
        s = re.sub(r"\b(left|right)\b", lambda m: "right" if m[1] == "left" else "left", s)
    return s


def order(step, seed):
    rows = []
    for i, g in enumerate(groups):
        epoch, pos = divmod((step - 1) * 6, len(g))
        key = (i, epoch, seed)
        if key not in perms:
            a = list(g)
            random.Random(seed + epoch * 2 + i).shuffle(a)
            perms[key] = a
        rows += perms[key][pos : pos + 6]
    assert len(rows) == 12
    return rows


def item(job):
    row, flip = job
    a, s = pair(row)
    if flip:
        a, s = ImageOps.mirror(a), ImageOps.mirror(s)
    text = "a realistic photograph, " + caption(row, flip) + ", natural lighting"
    return (
        pix(s, 336),
        pix(s, 224),
        pix(a, 512),
        pix(a, 224),
        text,
        row["sample_id"],
        flip,
        caption(row, flip) != caption(row, False),
    )


perms = {}


def jobs(pool, j, seed):
    rng = random.Random(200003 * seed + j)
    return [pool.submit(item, (r, rng.random() < 0.5)) for r in order(j, seed)]


def digest(a):
    h = hashlib.sha256()
    for x in a:
        if torch.is_tensor(x):
            x = x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        else:
            x = json.dumps(x).encode("utf8")
        h.update(x)
    return h.hexdigest()


# Photo j queries the best locally supported sketch i in the 3x3 neighborhood.
# Center the pair matrix as in V15. Use a smooth monotone map, no top-k.
@torch.no_grad()
def importance(h, dp, sk):
    ink = F.avg_pool2d((1 - sk.float().mean(1, keepdim=True) / 255 > 0.35).float(), 21) > 0.005
    x = R.unit(h)
    p = R.unit(dp)
    xy = x @ p.transpose(-1, -2)
    sim = xy - 0.5 * xy.mean(1, keepdim=True) - 0.5 * xy.mean(2, keepdim=True)
    grid = torch.cartesian_prod(torch.arange(16, device=sk.device), torch.arange(16, device=sk.device))
    near = (grid[:, None] - grid[None]).abs().amax(2) <= 1
    valid = near[None] & ink.flatten(1)[:, :, None]
    high = sim.masked_fill(~valid, -torch.inf).amax(1)
    score = (high / 0.1).sigmoid().view(len(h), 1, 16, 16)
    wt = 1 + 1.5 * R.smooth(score)
    wt = wt / wt.mean((1, 2, 3), keepdim=True)
    return wt, score


@torch.no_grad()
def shared(work, j, seed, geo=None, policy=None):
    out = list(zip(*(q.result() for q in work)))
    sk, sx, photo, ph = [torch.stack(s).cuda() for s in out[:4]]
    txt, names, flips, rewritten = out[4:]
    z = (
        torch.cat([R.e.vae.encode(q).latent_dist.mode() for q in (photo.float() / 127.5 - 1).split(4)])
        * R.e.vae.config.scaling_factor
    )
    c, p = extract(R.v, sk)
    h = R.df(R.d, sx)
    dp = R.df(R.d, ph)
    wt, score = importance(h, dp, sk)
    t = torch.randint(
        0,
        1000,
        (12,),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(100019 * seed + j),
    )
    eps = R.noise(z, 100043 * seed + j)
    x = R.sch.add_noise(z, eps, t)
    valid = ((t >= 200) & (t <= 850)).nonzero().flatten()
    teaching = []
    if len(valid):
        lines_txt = R.e.text(list(txt))
        for ix in valid.split(4):
            gg = torch.zeros(len(ix), 8, 768, device="cuda")
            ll = torch.zeros(len(ix), 256, 768, device="cuda")
            target = R.predict(R.e.net, R.e.route, x[ix], t[ix], lines_txt[ix], gg, ll, R.m.scales())
            teaching.append((ix, target))
    a = dict(c=c, p=p, h=h, z=z, dp=dp, wt=wt, eps=eps, t=t, x=x)
    subset = policy.select(names, j) if geo is not None else [0, 1, 6, 7]
    b = {k: v[subset] for k, v in a.items() if k in ("c", "p", "h", "z")}
    if geo is not None:
        v,w,ink = geo.batch([names[i] for i in subset],[flips[i] for i in subset])
        b.update(vertices=v, weight=w, ink=ink, photo=photo[subset],
                 selected=[names[i] for i in subset], loss_weight=policy.loss_weights(w),
                 rho_ref=policy.reference)
        assert torch.equal(ink, F.avg_pool2d(
            (1-sk[subset].float().mean(1)/255>.35).float(),21).flatten(1)>.005)
    auxeps = R.noise(b["z"], 100049 * seed + j)
    info = dict(
        ids=names,
        flips=flips,
        direction=sum(rewritten),
        choices=sum(n in CAPTION_INDEX for n in names),
        teacher_examples=[(names[q],txt[q]) for q in valid.tolist()[:2]],
        valid=len(valid),
        t=t.tolist(),
        weight_min=wt.min().item(),
        weight_max=wt.max().item(),
        weight_mean=wt.mean().item(),
        mask=score.mean().item(),
        sha=digest([names, flips, txt, t, eps, auxeps, wt]),
        conditioning=digest([c, p, h, z, dp]) if j in [1, 4, 100, 320, 700, 1000] else None,
    )
    return a, b, auxeps, teaching, info

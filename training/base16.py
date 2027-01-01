"""From random initialization. No learned sketch adapters are loaded."""

from pathlib import Path
import time, json, hashlib, os
import torch, cv2, numpy as np
from torch import nn
import torch.nn.functional as F
from diffusers import DDPMScheduler
import data14
from data14 import pair
from audited import records
from data12 import pix, vision, extract, SD
from sample12 import Sampler
from sketchvision.model import predict, Three
from sketchvision.vision import load_dino

D = Path(__file__).resolve().parent
W = D.parent / "weights"
start = time.time()


def log(*args):
    print(time.strftime("%H:%M:%S"), round(time.time() - start, 1), *args, flush=True)


def save(name, obj):
    p = D / name
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(".partial")
    q.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False))
    q.replace(p)


def load(path):
    return json.loads(path.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


torch.set_num_threads(4)
cv2.setNumThreads(1)
torch.manual_seed(151219)
torch.cuda.set_per_process_memory_fraction(0.92)
log("GPU", torch.cuda.get_device_name(), torch.cuda.mem_get_info())
cfg = load(D / "val15.json")
assert sha(D / "val15.json") == "0d54e7f551e9d668d51bc15e10e355b44b28465a71ec6c52e770ac7a39402922"
db = {r["sample_id"]: r for r in records("val")}
names = list(cfg)
assert names == ["fs_coco", "sfsd"]
ids = sum([cfg[q]["images"] for q in names], [])
assert len(set(ids)) == 64 and all(db[i]["split"] == "val" for i in ids)


def batch(ids):
    a, s = zip(*(pair(db[k]) for k in ids))
    return list(a), list(s)


def aspx(a, n):
    return torch.stack([pix(x, n) for x in a]).cuda()


def latent(photos):
    return (
        e.vae.encode(aspx(photos, 512).float() / 127.5 - 1).latent_dist.mode()
        * e.vae.config.scaling_factor
    )


def dino():
    return load_dino(W / "dino.safetensors")


def df(m, x):
    x = x.cuda().float() / 255
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    with torch.autocast("cuda", torch.bfloat16):
        return m.forward_features(x)[:, 1:].float()


def unit(x):
    return F.normalize(x.float(), dim=-1)


def pred(x, t, g, l):
    return predict(e.net, e.route, x, t, e.style.expand(len(x), -1, -1), g, l, m.scales())


def zero(x):
    return torch.zeros_like(x)


def smooth(m):
    return F.avg_pool2d(F.interpolate(m, size=64, mode="bilinear", align_corners=False), 7, 1, 3)


def newproj():
    q = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Linear(768, 768, bias=False)).cuda()
    nn.init.zeros_(q[1].weight)
    return q


def fused(x, d):
    h = m.patch(x.float()) + proj(d.float())
    h = h + (m.row + m.col).flatten(1, 2)
    return m.readout(m.blocks(h))


@torch.no_grad()
def setup_bias():
    # Trigger the original -18 spatial bias cache once, then scale all four cached matrices.
    pred(
        torch.zeros(1, 4, 64, 64, device="cuda"),
        torch.tensor([500], device="cuda"),
        torch.zeros(1, 8, 768, device="cuda"),
        torch.zeros(1, 256, 768, device="cuda"),
    )
    assert set(e.route.bias) == {64, 256, 1024, 4096}
    e.route.bias = {k: r * 4.0 for k, r in e.route.bias.items()}


import random

seed = 151219


def randseed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def initial(s):
    randseed(s)
    net = Three("attn").cuda().train()
    project = newproj().train()
    assert net.global_head[-1].out_features == 8 * 768
    mu = load(D / "mean.json")
    mu["mean"] = torch.tensor(mu["mean"], dtype=torch.float32)
    assert mu["info"]["samples"] == 17436 and mu["mean"].shape == (768,) and mu["mean"].norm() > 0
    net.mean.copy_(mu["mean"])
    assert not torch.count_nonzero(project[1].weight)
    return net, project


def makegroups(model, project):
    gp = [*model.global_head.parameters(), model.gate_g]
    lp = [
        p for n, p in model.named_parameters() if not n.startswith("global_head") and n != "gate_g"
    ] + list(project.parameters())
    assert sum(x.numel() for x in lp) == 16165392
    assert not (set(lp) & set(gp))
    return lp, gp


def signature(model, project):
    return hashlib.sha256(
        b"".join(
            p.detach().cpu().numpy().tobytes()
            for p in [*model.state_dict().values(), *project.state_dict().values()]
        )
    ).hexdigest()


def activate(model, project):
    global m, proj, lp, gp
    m, proj = model, project
    lp, gp = makegroups(model, project)
    e.model = m


def ext(images):
    c, p = extract(v, aspx(images, 336))
    h = df(d, aspx(images, 224))
    return c, p, h


def noise(z, seed):
    return torch.randn(z.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))


ident = {"base.safetensors": sha(W / "dino.safetensors"), "data14.py": sha(Path(data14.__file__))}
assert ident["base.safetensors"] == "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"
e = Sampler()
sch = DDPMScheduler.from_pretrained(SD + "/scheduler")
activate(*initial(seed))
setup_bias()
v, d = vision(), dino()
assert all(not p.requires_grad for net in [e.net, e.vae, v, d, e.encoder] for p in net.parameters())
log(
    "FRESH",
    signature(m, proj),
    "mean",
    float(m.mean.norm()),
    "local",
    sum(x.numel() for x in lp),
    "global",
    sum(x.numel() for x in gp),
)
if __name__ == "__main__":
    with torch.no_grad():
        _, sk = batch(ids[:4])
        c, p, h = ext(sk)
        g = m.glob(c)
        l = fused(p, h)
        assert g.shape == (4, 8, 768) and l.shape == (4, 256, 768)
        ims = e.render((g, l), [761005 + j for j in range(4)])
        assert all(im.size == (512, 512) for im in ims)
        log("PASS 8 token smoke", g.shape, l.shape)

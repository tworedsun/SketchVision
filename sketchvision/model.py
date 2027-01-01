"""Disjoint style/global/local softmax. Only sketch branches and their scales are learned."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        self.norm = nn.LayerNorm(768)
        # Both alternatives have precisely 4 * width^2 token-mixer weights.
        self.up = nn.Linear(768, 2304 if arch == "attn" else 1536, bias=False)
        self.down = nn.Linear(768 if arch == "attn" else 1536, 768, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768))

    def forward(self, h):
        z = self.up(self.norm(h))
        if self.arch == "attn":
            q, k, v = z.reshape(len(h), 256, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind(0)
            z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        else:
            z = F.gelu(z)
        h = h + self.down(z)
        return h + self.ff(h)


class Three(nn.Module):
    def __init__(self, arch):
        super().__init__()
        assert arch in ("attn", "point")
        self.arch = arch
        self.register_buffer("mean", torch.zeros(768))
        self.global_head = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 1536), nn.GELU(), nn.Linear(1536, 8 * 768)
        )
        self.patch = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 768))
        self.row = nn.Parameter(0.025 * torch.randn(1, 16, 1, 768))
        self.col = nn.Parameter(0.025 * torch.randn(1, 1, 16, 768))
        self.readout = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 768))
        for head in (self.global_head, self.readout):
            nn.init.normal_(head[-1].weight, std=0.002)
            nn.init.zeros_(head[-1].bias)
        self.gate_g = nn.Parameter(torch.zeros(16))
        self.gate_l = nn.Parameter(torch.zeros(16))
        self.blocks = nn.Sequential(Block(arch), Block(arch))

    def glob(self, cls):
        return self.global_head(cls.float() - self.mean).reshape(-1, 8, 768)

    def local(self, p):
        assert p.shape[1:] == (256, 1024)
        x = self.patch(p.float())
        x = x + (self.row + self.col).flatten(1, 2).to(x.dtype)
        return self.readout(self.blocks(x))

    def forward(self, cls, p):
        return self.glob(cls), self.local(p)

    def scales(self):
        return self.gate_g.sigmoid() * 2, self.gate_l.sigmoid() * 2


class Route:
    def __init__(self):
        self.bias = {}
        self.spatial_bias = -18.0
        self.ctx = None
        self.measure = False
        self.stats = []

    def set(self, g, l, gg, gl):
        assert g.shape == (len(l), 8, 768) and l.shape[1:] == (256, 768)
        if hasattr(self, "bridge"):
            k = l.detach().float()
            g = g.float() + self.bridge(g.float(), k, k, need_weights=False)[0]
        self.ctx = g.bfloat16(), l.bfloat16(), gg, gl
        self.calls = 0
        self.stats = []

    def attn(self, idx, attn, hidden_states, encoder_hidden_states, attention_mask):
        assert self.ctx is not None and attention_mask is None and not attn.residual_connection
        x = hidden_states
        n, s, w = x.shape

        def split(a):
            return a.reshape(n, -1, attn.heads, w // attn.heads).transpose(1, 2)

        q = split(attn.to_q(x))

        def attend(a, bias=None):
            return F.scaled_dot_product_attention(
                q, split(attn.to_k(a)), split(attn.to_v(a)), attn_mask=bias
            )

        assert encoder_hidden_states.shape == (n, 77, 768)
        g, l, gg, gl = self.ctx
        if s not in self.bias:

            def grid(t):
                a = (torch.arange(t, device=x.device) + 0.5) / t
                return torch.cartesian_prod(a, a)

            delta = grid(math.isqrt(s))[:, None] - grid(16)[None]
            self.bias[s] = (self.spatial_bias * delta.square().sum(-1)).to(x.dtype)[None, None].contiguous()
        style = attend(encoder_hidden_states)
        global_out = attend(g) * gg[idx].to(q.dtype)
        local_out = attend(l, self.bias[s]) * gl[idx].to(q.dtype)
        if getattr(self, "remove", 0):
            local_out = local_out - self.remove * local_out.mean(dim=2, keepdim=True)
        if self.measure:
            self.stats.append(
                torch.stack(
                    [a.float().square().mean().sqrt() for a in (style, global_out, local_out)]
                ).detach()
            )
        out = style + global_out + local_out
        self.calls += 1
        return (
            attn.to_out[1](attn.to_out[0](out.transpose(1, 2).reshape(n, s, w)))
            / attn.rescale_output_factor
        )


class Processor:
    def __init__(self, route, i):
        self.r = route
        self.i = i

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        return self.r.attn(self.i, attn, hidden_states, encoder_hidden_states, attention_mask)


def attach(net):
    layers = [m for k, m in net.named_modules() if k.endswith("attn2")]
    assert len(layers) == 16
    r = Route()
    for i, layer in enumerate(layers):
        layer.set_processor(Processor(r, i))
        # In CFG zero visual values must exactly reproduce the original text-only negative branch.
        assert layer.to_v.bias is None
    return r


def predict(net, route, x, t, style, g, l, scales):
    route.set(g, l, *scales)
    y = net(x.bfloat16(), t, encoder_hidden_states=style.bfloat16(), return_dict=False)[0].float()
    assert route.calls == 16
    route.ctx = None
    return y

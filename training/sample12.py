"""SD1.5, three independent attention branches. One sketch is sufficient at inference."""

import torch
from PIL import Image
from diffusers import UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from data12 import SD, STYLE
import os
from sketchvision.model import Three, attach, predict

ARM = os.getenv("ARM", "attn")
assert ARM in ("attn", "point")

from dynamic import solver
from sketchvision import NEGATIVE as NEG


class Sampler:
    def __init__(self):
        self.net = (
            UNet2DConditionModel.from_pretrained(SD + "/unet", torch_dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.vae = AutoencoderKL.from_pretrained(SD + "/vae").eval().requires_grad_(False).cuda()
        self.tokenizer = CLIPTokenizer.from_pretrained(SD + "/tokenizer")
        self.encoder = (
            CLIPTextModel.from_pretrained(SD + "/text_encoder", torch_dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.neg = self.text([NEG] * 4)
        self.style = self.text([STYLE])
        self.route = attach(self.net)
        self.model = Three(ARM).eval().requires_grad_(False).cuda()

    def text(self, prompts):
        ids = self.tokenizer(
            prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        ).input_ids.cuda()
        return self.encoder(ids)[0]

    @torch.inference_mode()
    def render(self, ctx, seeds):
        n = len(seeds)
        g, l = ctx
        assert (
            g.shape == (n, 8, 768)
            and l.shape == (n, 256, 768)
            and 1 <= n <= 4
            and g.isfinite().all()
            and l.isfinite().all()
        )
        context = torch.cat([self.neg[:n], self.style.expand(n, -1, -1)])
        g = torch.cat([torch.zeros_like(g), g])
        l = torch.cat([torch.zeros_like(l), l])
        z = torch.cat(
            [
                torch.randn(
                    1, 4, 64, 64, device="cuda", generator=torch.Generator("cuda").manual_seed(int(i))
                )
                for i in seeds
            ]
        )
        sch = solver("karras_cfg5", SD + "/scheduler")
        sch.set_timesteps(20, device="cuda")
        z = z * sch.init_noise_sigma
        for k, t in enumerate(sch.timesteps):
            x = sch.scale_model_input(z.repeat(2, 1, 1, 1), t)
            u, v = predict(self.net, self.route, x, t, context, g, l, self.model.scales()).chunk(2)
            z = sch.step(u + 3 * (v - u), t, z, return_dict=False)[0]
        y = self.vae.decode(z / self.vae.config.scaling_factor, return_dict=False)[0]
        assert torch.isfinite(y).all()
        rgb = ((y / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(im) for im in rgb]

"""Run SketchVision's 30k checkpoint with fixed CFG 3 for all 20 steps."""
import argparse
import gc
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

from sketchvision import GUIDANCE, NEGATIVE, SIGNATURE, STYLE
from sketchvision.model import Three, attach, predict
from sketchvision.vision import encode, load_clip, load_dino


def read_sketch(path):
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        canvas = Image.new("RGB", rgba.size, "white")
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas


def load_adapter(path):
    modules = {
        "model": Three("attn"),
        "projection": nn.Sequential(nn.LayerNorm(768, elementwise_affine=False),
                                    nn.Linear(768, 768, bias=False)),
        "bridge": nn.MultiheadAttention(768, 12, bias=False, batch_first=True),
    }
    tensors = load_file(str(path))
    digest = hashlib.sha256()
    for group, module in modules.items():
        state = {key: tensors.pop(group + "." + key) for key in module.state_dict()}
        module.load_state_dict(state, strict=True)
        for tensor in module.state_dict().values():
            digest.update(tensor.contiguous().numpy().tobytes())
    if tensors or digest.hexdigest() != SIGNATURE:
        raise ValueError("Expected SketchVision GLR + SCAS Final, step 30000")
    return [net.eval().requires_grad_(False).cuda() for net in modules.values()]


class Generator:
    def __init__(self, folder, adapter):
        self.model, self.proj, bridge = load_adapter(adapter)
        self.sd = folder / "sd15"
        tokenizer = CLIPTokenizer.from_pretrained(str(self.sd / "tokenizer"))
        encoder = CLIPTextModel.from_pretrained(
            str(self.sd / "text_encoder"), torch_dtype=torch.bfloat16
        ).eval().cuda()
        ids = tokenizer([NEGATIVE, STYLE], padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").input_ids.cuda()
        self.context = encoder(ids)[0]
        del encoder
        self.net = UNet2DConditionModel.from_pretrained(
            str(self.sd / "unet"), torch_dtype=torch.bfloat16
        ).eval().cuda()
        self.vae = AutoencoderKL.from_pretrained(str(self.sd / "vae")).eval().cuda()
        self.route = attach(self.net)
        self.route.bridge = bridge
        self.route.remove = 1.0
        self.route.spatial_bias = -72.0

    def render(self, features, seed):
        cls, patch, dino = features
        m = self.model
        g = m.glob(cls)
        cells = m.patch(patch.float()) + self.proj(dino.float())
        local = m.readout(m.blocks(cells + (m.row + m.col).flatten(1, 2)))
        g = torch.cat([torch.zeros_like(g), g])
        local = torch.cat([torch.zeros_like(local), local])
        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            str(self.sd / "scheduler"), algorithm_type="dpmsolver++", use_karras_sigmas=True
        )
        scheduler.set_timesteps(len(GUIDANCE), device="cuda")
        rng = torch.Generator("cuda").manual_seed(seed)
        z = torch.randn(1, 4, 64, 64, device="cuda", generator=rng) * scheduler.init_noise_sigma
        for t, cfg in zip(scheduler.timesteps, GUIDANCE):
            x = scheduler.scale_model_input(z.repeat(2, 1, 1, 1), t)
            u, v = predict(self.net, self.route, x, t, self.context, g, local, m.scales()).chunk(2)
            z = scheduler.step(u + cfg * (v - u), t, z, return_dict=False)[0]
        image = self.decode(z / self.vae.config.scaling_factor)
        if not torch.isfinite(image).all():
            raise ValueError("Non-finite VAE output")
        rgb = ((image[0] / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
        return Image.fromarray(rgb.cpu().numpy())

    def decode(self, latent):
        # Preserve the same denoised latent if full-resolution decoding runs out of VRAM.
        if self.vae.device.type == "cuda":
            try:
                return self.vae.decode(latent, return_dict=False)[0]
            except torch.cuda.OutOfMemoryError:
                print("Using CPU for VAE decoding for the rest of this batch.")
        self.vae.cpu()
        torch.cuda.empty_cache()
        return self.vae.decode(latent.cpu(), return_dict=False)[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sketch", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", default=[761000])
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A CUDA device with BF16 support is required.")
    if len({p.stem for p in args.sketch}) != len(args.sketch):
        parser.error("Give each input a different filename stem.")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.92)
    args.out.mkdir(parents=True, exist_ok=True)
    adapter = args.adapter or args.weights / "sketchvision-30k.safetensors"
    print("Encoding sketches on", torch.cuda.get_device_name())
    clip = load_clip(args.weights / "clip")
    dino = load_dino(args.weights / "dino.safetensors")
    features = [encode(read_sketch(path), clip, dino) for path in args.sketch]
    del clip, dino
    gc.collect()
    torch.cuda.empty_cache()
    generator = Generator(args.weights, adapter)
    print("Verified adapter", SIGNATURE)
    for seed in args.seed:
        for path, feature in zip(args.sketch, features):
            start = perf_counter()
            image = generator.render(feature, seed)
            dest = args.out / f"{path.stem}_{seed}.png"
            image.save(dest)
            torch.cuda.empty_cache()
            print(dest, f"{perf_counter() - start:.2f} s")
    print(f"Peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()

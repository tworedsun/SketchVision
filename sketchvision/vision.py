"""Sketch preprocessing shared by the command line and the training reference."""
import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from timm.layers import resample_abs_pos_embed
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection


def pix(image, side):
    resized = image.resize((side, side), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(resized)).permute(2, 0, 1).contiguous()


def load_clip(folder):
    # Both an original local CLIP snapshot and an extracted vision tower work.
    vision_only = folder / "vision_only.pt"
    if vision_only.exists():
        config = CLIPVisionConfig.from_pretrained(str(folder))
        state = torch.load(vision_only, map_location="cpu", weights_only=True, mmap=True)
        net = CLIPVisionModelWithProjection(config).half()
        net.load_state_dict(state, strict=True)
    else:
        net = CLIPVisionModelWithProjection.from_pretrained(
            str(folder), torch_dtype=torch.float16, local_files_only=True
        )
    return net.eval().requires_grad_(False).cuda()


def load_dino(path):
    net = timm.create_model("vit_base_patch14_dinov2.lvd142m", img_size=224, pretrained=False)
    state = load_file(str(path))
    state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], [16, 16])
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).cuda()


def extract(net, pixels):
    x = pixels.cuda().float() / 255
    mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    std = x.new_tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    out = net(((x - mean) / std).half(), output_hidden_states=True)
    # Pool the penultimate 24 x 24 patch grid by exact overlap with 16 x 16 cells.
    raw = out.hidden_states[-2][:, 1:].float().reshape(len(x), 24, 24, 1024)
    a = torch.arange(24, device=x.device)[None, :]
    b = torch.arange(16, device=x.device)[:, None] * 1.5
    weight = (torch.minimum(a + 1, b + 1.5) - torch.maximum(a, b)).clamp_min(0) / 1.5
    rows = torch.einsum("ri,bijc->brjc", weight, raw)
    cells = torch.einsum("sj,brjc->brsc", weight, rows).flatten(1, 2)
    return out.image_embeds.half(), cells.half()


def encode(image, clip, dino):
    cls, patches = extract(clip, pix(image, 336)[None])
    x = pix(image, 224)[None].cuda().float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = dino.forward_features((x - mean) / std)[:, 1:].float()
    return cls, patches, features

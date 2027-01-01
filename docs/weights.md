# Local model files

[English overview](../README.md) · [中文主页](../README.zh-CN.md)

The command line reads local files. It does not download weights or send sketches to a service. Use a trusted local copy of each frozen backbone. The SketchVision adapter is packaged separately from the GitHub source.

```text
weights/
├── sketchvision-30k.safetensors
├── clip/
│   ├── config.json
│   └── vision_only.pt
├── dino.safetensors
└── sd15/
    ├── scheduler/
    ├── text_encoder/
    ├── tokenizer/
    ├── unet/
    └── vae/
```

| Component | Local preparation |
| --- | --- |
| SketchVision | Place the release adapter in the top level of the weights folder. It contains the global and local branches, attention gates, DINO projection, bridge and training feature mean. |
| Stable Diffusion 1.5 | Use a Diffusers-format SD 1.5 directory, including component configs, tokenizer files and weights with standard filenames. The tested copy uses FP16 checkpoint tensors and unqualified safetensors filenames. |
| CLIP | Use the 336 px version of OpenAI CLIP ViT-L/14. The tested layout is a vision tower with projection saved as a PyTorch state dict plus the original config. A complete local Transformers snapshot in the same folder is an alternative loader path. |
| DINOv2 | Copy model.safetensors from the timm checkpoint vit_base_patch14_dinov2.lvd142m as dino.safetensors. The code resamples its positional embedding for 224 px input. |

To use another location, pass `--weights PATH` and optionally `--adapter FILE`. With local files in place, inference does not need the original data indexes, optimizer, caption model or training environment.

## Identity checks

The adapter is checked on load against the SHA-256 of the ordered FP32 state tensors from the original run. This is distinct from the on-disk file hash. The converter [export_adapter.py](../tools/export_adapter.py) is only for the original checkpoint holder. It reads a known training state on CPU and exports the three inference groups without optimizer or training metadata.

| Artifact | SHA-256 |
| --- | --- |
| sketchvision-30k.safetensors | `cc629baa05aa903811df9ee52acd8402f50b45b5bf485192e49b995520dc14de` |
| Ordered adapter tensors | `4e855aaafc69d00c821ccc448b2e217f9f3c87f7741398bdd6b5406831f70141` |
| Original training checkpoint | `16f65e67558de1e016afec864b3ac9e34514fe65b36e3bf2a6eeed42387ff501` |
| DINOv2 file | `55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b` |
| Tested CLIP vision state | `bcfaa82c0706d74b5ba583dae2ec98287a3d564d5df407c8c26cc516f67b0cf0` |
| SD 1.5 U-Net | `c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21` |
| SD 1.5 VAE | `4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c` |
| SD 1.5 text encoder | `77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e` |

The 50 example inputs come from FS-COCO and SFSD. See [the gallery manifest](../results/showcase.csv) for the original seeds. The sample commands use a CUDA generator. Outputs may vary with hardware, batch size and numerical kernels.

On machines with limited VRAM, the script frees the sketch encoders before loading the diffusion model. If full-resolution VAE decoding exhausts CUDA memory, it decodes the existing latent on CPU and keeps the decoder there for the remainder of that run. Denoising still requires a BF16-capable NVIDIA GPU.

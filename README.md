<h1 align="center">SketchVision</h1>
<p align="center"><strong>From a single freehand scene sketch to a photograph</strong></p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="docs/gallery.md">Gallery</a> ·
  <a href="docs/weights.md">Weights</a> ·
  <a href="docs/evaluation.md">Evaluation</a> ·
  <a href="training/README.md">Training</a>
</p>

SketchVision turns a single scene sketch into a photograph-style image, filling in color, lighting and texture. All scenes share the same style prompt. No per-image caption is required.

<table>
  <tr>
    <th width="25%">Sketch</th><th width="25%">SketchVision</th>
    <th width="25%">Sketch</th><th width="25%">SketchVision</th>
  </tr>
  <tr>
    <td><img src="examples/01.png" width="230" alt="01 跃过林线 · examples"></td>
    <td><img src="assets/01.png" width="230" alt="01 跃过林线 · assets"></td>
    <td><img src="examples/02.png" width="230" alt="02 枝头侧影 · examples"></td>
    <td><img src="assets/02.png" width="230" alt="02 枝头侧影 · assets"></td>
  </tr>
  <tr>
    <td><img src="examples/03.png" width="230" alt="03 楼宇之间 · examples"></td>
    <td><img src="assets/03.png" width="230" alt="03 楼宇之间 · assets"></td>
    <td><img src="examples/04.png" width="230" alt="04 溪边的母子 · examples"></td>
    <td><img src="assets/04.png" width="230" alt="04 溪边的母子 · assets"></td>
  </tr>
</table>

[View all 50 selected pairs](docs/gallery.md) · 18 from FS-COCO and 32 from SFSD. The metrics below cover all 966 test sketches.

## Quick start

Use Python 3.10 and an NVIDIA GPU with BF16 support. Place the separate **SketchVision 30k adapter** and the three frozen backbones in [the local weights layout](docs/weights.md). From the repository root, run the following commands in a clean environment.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python inference.py --sketch examples/01.png --seed 1500437
```

Open `outputs/01_1500437.png`. To try your own scene, replace the input with a square, dark-on-white sketch. Transparent backgrounds are composited over white. You can pass several files after `--sketch` or multiple integers after `--seed`.

## How it works

**GLR + SCAS Final** trains a 29.15M-parameter adapter on 17,436 paired sketches and photos. Stable Diffusion 1.5, CLIP and DINOv2 remain frozen.

1. **Read the scene.** A CLIP image embedding produces eight global tokens. CLIP patches, projected DINOv2 features and position embeddings form a 16 × 16 local grid.
2. **Connect objects and layout.** The global tokens query the local grid through a bridge. Sixteen U-Net cross-attention layers read style, global and local information separately. Nearby grid cells receive more attention, and the local response is spatially centered.
3. **Learn from paired data.** During training, caption-based targets guide the global branch. The local branch learns from photo features aligned with the sketch using confidence-weighted correspondences. Neither the paired photo nor a per-image caption is needed at inference.

[Attention code](sketchvision/model.py) · [Training recipe](training/README.md) · [Inference code](inference.py)

## Results on 966 sketches

FS-COCO contributes 500 test sketches and SFSD contributes 466. Each system uses the same per-example seeds, 20 DPM-Solver++ steps with Karras sigmas, and one 512 × 512 output per sketch. CFG is fixed throughout each run.

| Model | Input | Updates | CFG | FID ↓ | KID ↓ | Photo CLIP ↑ | Sketch CLIP ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ControlNet | Sketch + caption | 5k | 5 | 47.657 | 0.003306 | **0.64273** | 0.40620 | **0.72663** |
| T2I-Adapter | Sketch + caption | 5k | 5 | 51.813 | 0.003781 | 0.59702 | 0.37029 | 0.78013 |
| **SketchVision** | Sketch | 30k | 3 | **46.031** | **0.002751** | 0.63183 | **0.45204** | 0.72715 |

SketchVision has the lowest FID and KID and the highest sketch CLIP in this comparison. ControlNet scores higher on photo CLIP and lower on LPIPS. Inputs, training budgets and CFG differ. Sketch CLIP measures visual similarity and cannot verify object counts or poses.

[By dataset](docs/evaluation.md) · [Unrounded scores](results/test.csv) · [Per-image records](results/per-image.csv)

```bash
python tools/check_results.py
```

This CPU-only check verifies the IDs, seeds, settings and 27 aggregate CLIP and LPIPS values. It does not recompute FID or KID.

## Acknowledgments

SketchVision builds on Stable Diffusion 1.5, CLIP, DINOv2, Diffusers and timm. The experiments use FS-COCO and SFSD, with ControlNet and T2I-Adapter as comparison systems.

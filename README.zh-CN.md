<h1 align="center">SketchVision · 一笔成景</h1>
<p align="center"><strong>从一张手绘场景草图生成照片风格图像</strong></p>
<p align="center">
  <a href="README.md">English</a> ·
  <a href="docs/gallery.md">完整画廊</a> ·
  <a href="docs/weights.md">权重配置</a> ·
  <a href="docs/evaluation.md">评测协议</a> ·
  <a href="training/README.md">训练说明</a>
</p>

SketchVision 根据一张手绘草图生成照片风格的场景，在保留构图的同时补全颜色、光照和材质。所有样本共用固定的摄影风格提示，用户无需逐图编写描述。

<table>
  <tr>
    <th width="25%">输入草图</th><th width="25%">生成结果</th>
    <th width="25%">输入草图</th><th width="25%">生成结果</th>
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

[查看全部 50 组精选草图与生成结果](docs/gallery.md) · FS-COCO 18 组，SFSD 32 组。下方指标按完整的 966 张测试集计算。

## 快速运行

建议使用 Python 3.10 与支持 BF16 的 NVIDIA 显卡。先按[权重目录说明](docs/weights.md)放好单独提供的 **SketchVision 30k 适配器**和三个冻结的基础模型，再在仓库根目录的独立 Python 环境中运行以下命令。

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python inference.py --sketch examples/01.png --seed 1500437
```

结果保存在 `outputs/01_1500437.png`。换成自己的图片时，建议使用方形、白底深色线条的草图，透明背景会自动填白。可在 `--sketch` 后传入多张图片，也可在 `--seed` 后指定多个种子。

## 方法

**GLR + SCAS Final** 在 17,436 对草图与照片上训练 29,150,752 个适配器参数。Stable Diffusion 1.5、CLIP 和 DINOv2 保持冻结。

1. **识别场景。** CLIP 整图特征映射为 8 个全局 token。CLIP 图块特征、DINOv2 投影和位置编码共同构成 16 × 16 局部网格。
2. **关联语义与位置。** 全局 token 通过桥接层读取局部网格。U-Net 的 16 个交叉注意力层分别读取风格、全局与局部条件。局部分支偏向邻近位置，并减去空间均值。
3. **利用配对监督。** 训练时，照片描述提供全局语义监督。局部分支根据草图与照片的匹配置信度学习对齐后的照片特征。推理时无需配对照片或逐图描述。

[注意力实现](sketchvision/model.py) · [训练流程](training/README.md) · [推理入口](inference.py)

## 966 张草图上的评测

测试集由 FS-COCO 的 500 张和 SFSD 的 466 张草图组成。三种方法使用相同的样本和逐图种子，均采用 20 步 DPM-Solver++ 与 Karras 噪声计划，每图生成一次，分辨率为 512 × 512。各方法全程使用表中的固定 CFG。

| 模型 | 逐图输入 | 步数 | CFG | FID ↓ | KID ↓ | 照片 CLIP ↑ | 草图 CLIP ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ControlNet | 草图与描述 | 5k | 5 | 47.657 | 0.003306 | **0.64273** | 0.40620 | **0.72663** |
| T2I-Adapter | 草图与描述 | 5k | 5 | 51.813 | 0.003781 | 0.59702 | 0.37029 | 0.78013 |
| **SketchVision** | 草图 | 30k | 3 | **46.031** | **0.002751** | 0.63183 | **0.45204** | 0.72715 |

本组对照中，SketchVision 的 FID、KID 最低，草图 CLIP 最高。ControlNet 的照片 CLIP 更高，LPIPS 更低。三种方法的输入、训练步数和引导强度不同，结果反映各自配置下的表现。草图 CLIP 衡量图像特征相似度，无法直接验证数量或姿态是否准确。

[分库结果](results/by-dataset.csv) · [原始精度汇总表](results/test.csv) · [逐图记录](results/per-image.csv)

```bash
python tools/check_results.py
```

无需 GPU 即可核验样本、种子、配置，复算合并及分库共 27 个 CLIP 与 LPIPS 均值。重算 FID 和 KID 还需要原始图像特征。

## 致谢

本项目基于 Stable Diffusion 1.5、CLIP、DINOv2、Diffusers 与 timm 实现，使用 FS-COCO 和 SFSD 数据集，并选用 ControlNet 与 T2I-Adapter 进行对照。

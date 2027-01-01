# Evaluation protocol

[English overview](../README.md) · [中文主页](../README.zh-CN.md) · [Pooled results](../results/test.csv) · [Per-dataset results](../results/by-dataset.csv)

## Fixed comparison

All three systems use the same 966 sketches, sample IDs and seeds. Each generates one 512 × 512 image in 20 DPM-Solver++ steps with Karras sigmas. No candidate selection is applied. These are results on a project split used in earlier iterations.

| Split | FS-COCO | SFSD | Total |
| --- | ---: | ---: | ---: |
| Train | 9,024 | 8,412 | 17,436 |
| Validation | 476 | 444 | 920 |
| Test | 500 | 466 | 966 |

| System | Conditioning supplied per example | Updates | Fixed CFG |
| --- | --- | ---: | ---: |
| ControlNet | Sketch and caption | 5,000 | 5 |
| T2I-Adapter | Sketch and caption | 5,000 | 5 |
| SketchVision · GLR + SCAS Final | Sketch | 30,000 | 3 |

Training budgets, guidance and per-example inputs differ. These results compare the three configurations as used. They do not isolate the effect of one architectural change. The two comparison models are project fine-tunes. The release adapter contains only SketchVision parameters and its feature mean.

## Results by dataset

| Dataset | System | FID ↓ | KID ↓ | Photo CLIP ↑ | Sketch CLIP ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FS-COCO | ControlNet | 78.416 | 0.003590 | 0.60595 | 0.37290 | 0.75241 |
| FS-COCO | T2I-Adapter | 85.352 | 0.004896 | 0.57137 | 0.34399 | 0.79172 |
| FS-COCO | SketchVision | 76.687 | 0.003205 | 0.59101 | 0.42392 | 0.75172 |
| SFSD | ControlNet | 59.115 | 0.002893 | 0.68220 | 0.44192 | 0.69896 |
| SFSD | T2I-Adapter | 62.620 | 0.002889 | 0.62453 | 0.39851 | 0.76771 |
| SFSD | SketchVision | 56.606 | 0.002150 | 0.67562 | 0.48221 | 0.70078 |

## Reading the scores

- **FID and KID** compare generated and paired photo distributions with the final pooling features of pytorch-fid InceptionV3. KID is the raw unbiased estimate on the full set with the cubic kernel (x·y/d + 1)³. Pooled and per-dataset scores are computed separately. Do not average the two dataset FIDs.
- **Photo CLIP and sketch CLIP** are mean cosine similarities of CLIP ViT-L/14@336 image embeddings. Each generated image is compared separately with its paired photo and input sketch. SketchVision also uses this CLIP encoder. These scores cannot establish exact position, count or pose fidelity.
- **LPIPS** uses AlexNet and 512 px RGB pairs scaled to [−1, 1]. A plausible alternative photo can differ from the one paired reference.

## Audit the records

Run `python tools/check_results.py` from the repository root with Python's standard library. It checks the [test manifest](../results/test-cases.json), run settings, IDs, seeds and pooled and per-dataset means for both CLIP scores and LPIPS from the [paired records](../results/per-image.csv). Columns prefixed with cn, t2i and glr correspond to ControlNet, T2I-Adapter and SketchVision.

This audit checks stored results. Recomputing FID and KID requires the generated images and original reference set. The [50 gallery pairs](gallery.md) are a curated subset of these 966 cases.

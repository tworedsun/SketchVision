# Training reference

[Back to SketchVision](../README.md) · [Original training manifest](../results/training-plan.json)

The original run trained 29,150,752 adapter parameters from fresh initialization. Stable Diffusion 1.5, its VAE and text encoder, CLIP ViT-L/14@336 and DINOv2-B/14 stayed frozen. The global branch reads 8 tokens and the local branch receives a 16 × 16 grid. The bridge reads detached local features. Its output projection and the DINO projection start at zero.

## What is included

| File | Responsibility |
| --- | --- |
| [train.py](train.py) | Initialization, optimizer, previews, resume checks and checkpoints |
| [input16.py](input16.py) | Balanced batches, joint flips, image weighting and caption teacher |
| [engine16.py](engine16.py) | Denoising updates and branch-specific gradient budgets |
| [continuous.py](continuous.py) and [cache.py](cache.py) | Match stroke cells to the photo and fit a continuous 17 × 17 vertex grid |
| [scas_policy.py](scas_policy.py) and [local16.py](local16.py) | Sample coverage, confidence weighting and intermediate image supervision |
| [model.py](../sketchvision/model.py) | Shared attention implementation used for training and inference |

## Data requirements

This is a source reference for a specific run. The raw datasets, revised captions, audited input indexes and geometry cache are excluded. The scripts check exact index hashes and sample order, so raw dataset downloads alone will not reproduce the run. The released inference path is independent of these files.

The expected local layout is relative to the repository root.

```text
data/
  audited_indexes/
    train.jsonl
    val.jsonl
    sfsd-train-caption-index.json
  data/fscoco/           # paths as stored in the audited FS-COCO rows
  SFSD/
    images.tar
    sketchImgs.tar
weights/                 # frozen backbones as described in docs/weights.md
```

The records include sample_id, split, dataset, captions, image, sketch and rotate_cw. FS-COCO image fields are relative paths. SFSD fields contain an archive name, byte offset and length in an uncompressed tar. [audited.py](audited.py) selects the revised training description. The stored [mean](mean.json) is the training-only 768-dimensional CLIP feature mean. It is also embedded in the release adapter.

## Original recipe

Use 6 pairs per dataset per update, in microbatches of 4. AdamW uses weight decay 0.01, a 700-step warmup to 8e−5 and cosine decay to 6.4e−6 by step 30,000. The caption teacher acts on the global branch at diffusion timesteps 200–850 with gradient norm capped at 40% of its main gradient. SCAS starts at update 702 and runs on alternate updates, selecting two pairs per dataset. It rotates through prefixes of 1, 3, 5 and 7 denoising steps. Match reliability modulates the auxiliary local gradient up to 20% of the base local gradient. The bridge receives the main denoising gradient.

## Operating notes

With matching data, frozen backbones, a compatible Linux CUDA environment, OpenCV and the dependencies from the root, the entry points are as follows.

```bash
bash training/run.sh cache
bash training/run.sh smoke
bash training/run.sh start
# To resume a stopped run in the same working directory
bash training/run.sh resume
```

These commands are for separate stages. Run resume only for a paused training state. The inference adapter does not include optimizer state. The launcher uses Bash, flock and nvidia-smi. Training previews and [inference.py](../inference.py) use fixed CFG 3.

The packaged scripts use repository-relative paths, a shared model module, a JSON feature mean and a reduced set of dependencies. Original source hashes in the manifest identify the archival run before packaging. They are not checksums for this reorganized code. The packaged training pipeline has not been rerun end to end.

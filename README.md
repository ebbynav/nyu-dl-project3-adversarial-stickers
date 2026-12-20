# Adversarial stickers: do patches made against CNNs fool vision transformers?

NYU Deep Learning (Fall 2026), Project 3, team Survey Corps: Abhinav Sivakumar, Vedant Pradhan, Dhanushkumar Jayakumar.

Brown et al. (2017) showed that a printable *adversarial patch* (a "sticker") makes ImageNet CNNs label almost any
scene a **toaster**. Two later findings pull in opposite directions: invisible adversarial noise transfers poorly between
CNNs and vision transformers (Mahmood et al., ICCV 2021), yet ViTs are especially fragile to adversarial patches
(Fu et al., ICLR 2022; Gu et al., ECCV 2022). We ask:

1. Do toaster stickers made against CNNs fool ViTs, and vice versa?
2. **Our idea:** does a smoother, lower-frequency sticker (optimized at low resolution and upsampled) transfer better,
   across architectures and into the physical world? ViTs are less sensitive to high-frequency perturbations than CNNs
   (Shao et al., TMLR 2022), so low-frequency stickers may be the ones that cross the architecture gap.

> Status (Dec 20): E2 (size sweep) and E3 seed 0 (transfer matrix) are done, see `report/figures/`; E3 seeds 1-2,
> E4 (low-frequency stickers) and a training-recipe study are running. Who does what until the deadline: [TEAM.md](TEAM.md).

## Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate     # or python3.12 -m venv .venv
uv pip install -r requirements.txt && uv pip install -e .     # or pip install ...
pytest                                                        # 16 tests, CPU only, ~1 s
```

Data: [ImageNetV2 matched-frequency](https://github.com/modestyachts/ImageNetV2) (Recht et al., 2019), 10 images for each
of the 1,000 ImageNet classes. The first run downloads it (1.26 GB, SHA-256 checked) into `data/` and caches preprocessed
tensors in `data/cache/` (1.4 GB). Each class is split 6 / 1 / 3 into train (patch optimization), val (early stopping)
and test (every reported number); the split is committed in `splits/imagenetv2_seed0.json`.

Models (timm weights from the Hugging Face hub, downloaded on first use):

| Short name | Model | Family |
|---|---|---|
| `resnet50` | ResNet-50 (torchvision weights) | CNN |
| `densenet121` | DenseNet-121 (torchvision weights) | CNN |
| `convnext_t` | ConvNeXt-T | CNN |
| `effnet_b0` | EfficientNet-B0 | CNN |
| `vit_b16` | ViT-B/16 (AugReg, IN-21k pretrained) | ViT |
| `deit_s` | DeiT-S | ViT |
| `swin_t` | Swin-T | ViT |

All models get the same preprocessed pixels (resize 256, centre crop 224) and apply their own normalization inside
`NormalizedModel`, so a patch is rendered once and identical pixels reach every model.

## Usage

```bash
# Clean top-1 accuracy of every model on the test split
python -m advpatch.evaluate --models all --out runs/eval/clean_test.json

# Control patches (real toaster photo, noise, grey) at several sizes
python scripts/make_controls.py --scales 0.05 0.10 0.15 0.20 0.25

# Train a toaster patch covering 10% of the image against ResNet-50 (full resolution)
python -m advpatch.train_patch --sources resnet50 --scale 0.10 --seed 0 --out runs/patches/e2/resnet50_s0.10_full_seed0

# ... the same against an ensemble, parameterized at 16x16 (low-frequency sticker)
python -m advpatch.train_patch --sources resnet50,vit_b16 --scale 0.10 --res 16 --seed 0 --out runs/patches/e4/mix_r16_seed0

# Evaluate patches on all seven models at fixed placements (2 per test image)
python -m advpatch.evaluate --patches runs/patches/e2/*/patch.pt --out runs/eval/e2.json
```

On a 16 GB Mac use the default batch sizes; on an A100 pass `--batch-size 250` to `evaluate`.

## Method in brief

* **Patch rendering** (`src/advpatch/patch.py`): differentiable `affine_grid`/`grid_sample` pasting with random area
  (±20%), rotation (±22.5°), position (always fully inside the image) and mild brightness/contrast jitter during training:
  Expectation over Transformation (Athalye et al., 2018).
* **Training** (`src/advpatch/train_patch.py`): Adam (lr 0.05, cosine decay) on the mean cross-entropy toward class 859
  over the source models, 1,000 steps of 32 images (validation every 200); the best patch on the validation split (source models only) is kept.
* **Evaluation** (`src/advpatch/evaluate.py`): targeted success = fraction of (test image, placement) pairs classified as
  toaster, over the 2,997 test images that are not toasters, 2 seeded placements each; identical placements for every
  patch of a given size and every model.

## Repository layout

```
src/advpatch/   data.py models.py patch.py train_patch.py evaluate.py utils.py
scripts/        make_controls.py (more to come: experiment pipelines, figures, webcam demo)
tests/          test_patch.py
splits/         imagenetv2_seed0.json
runs/           patches/ (patch.png, patch.pt, train.json) and eval/ (JSON summaries)
```

## Acknowledgments

Code written with help from Claude Code (Anthropic); all results were checked by the team. Pretrained models from
[timm](https://github.com/huggingface/pytorch-image-models); baseline attacks from
[torchattacks](https://github.com/Harry24k/adversarial-attacks-pytorch).

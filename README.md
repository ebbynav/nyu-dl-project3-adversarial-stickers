# Adversarial stickers: do patches made against CNNs fool vision transformers?

NYU Deep Learning (Fall 2026), Project 3, team Survey Corps:

* **Abhinav Sivakumar:** the sticker library (`patch.py`, `train_patch.py`, `evaluate.py`), E2-E4, recipe twins, zoo
  and ensembles (Mac and NYU HPC), model similarity, statistics, failure analysis, figures, README and notebook.
* **Vedant Pradhan:** E1 invisible-noise baseline and E6 defenses (`attacks.py`, `defenses.py`; see [`vedant/`](vedant)).
* **Dhanushkumar Jayakumar Vasuki:** E5 printed stickers (`classify_photos.py`, the photos in `results/physical/`), saliency maps (`viz.py`, `run_attention.py`) and the webcam demo.

The task split we worked from is in [TEAM.md](TEAM.md).

Brown et al. (2017) showed that a printable *adversarial patch* (a "sticker") makes ImageNet CNNs label almost any
scene a **toaster**. Two later findings pull in opposite directions: invisible adversarial noise transfers poorly between
CNNs and vision transformers (Mahmood et al., ICCV 2021), yet ViTs are especially fragile to adversarial patches
(Fu et al., ICLR 2022; Gu et al., ECCV 2022). We train universal toaster stickers (10% of the image) against 7
ImageNet models, 3 seeds each, and score every sticker on every model at the same 5,994 fixed test placements. We ask:

1. Do toaster stickers made against CNNs fool ViTs, and vice versa?
2. **Our idea:** does a smoother, lower-frequency sticker (optimized at low resolution and upsampled) transfer better?
   ViTs are less sensitive to high-frequency perturbations than CNNs (Shao et al., TMLR 2022).
3. If neither explains transfer, what does? We test the training recipe with same-architecture "recipe twins" and a
   zoo of 11 sets of ResNet-50 weights, and measure which kind of model similarity predicts transfer.

## Results

Numbers are targeted success (% of non-toaster test images, 2 placements each, classified as toaster), mean over 3
seeds, with 95% bootstrap CIs over seeds and images in brackets (`scripts/stats.py`). Figures are in
[`report/figures/`](report/figures), tables in [`results/tables/`](results/tables);
[`sticker_gallery.png`](report/figures/sticker_gallery.png) shows what the stickers look like.

* **White-box stickers work; controls don't.** A 10% sticker reaches 97-100% on the model it was trained on (98.9%
  over 125,874 white-box trials). A real toaster photo of the same size reaches at most 3.7%, noise 0.0%.
* **Invisible noise sets the baseline** ([E1](report/figures/e1_noise_transfer.png)). Untargeted L-inf noise
  (eps 4/255, 10 steps, 999 images) fools its own model 98-100% of the time but the other six models only 19.3% on
  average with PGD, 28.1% with MI-FGSM and 34.0% with DI-FGSM (fooling rate: correct when clean, wrong after the
  attack). Which pairs transfer well is similar for noise and stickers: the Spearman correlation between the two
  42-pair transfer matrices is 0.54 [0.24, 0.79] for PGD (95% CI from resampling source models).
* **Transfer does not follow the CNN/ViT split** ([E3 matrix](report/figures/e3_transfer_matrix.png)). ResNet-50
  stickers fool DenseNet-121 53.2% [49.7, 57.0] but ConvNeXt-T only 27.7%; Swin-T stickers fool ConvNeXt-T
  58.7% [57.2, 60.1]; ConvNeXt-T stickers fool almost nothing else (ResNet-50: 1.7% [0.2, 4.2]). DeiT-S stickers
  fool ViT-B/16 51.4% [46.1, 59.1]. Averaged by family, ViT stickers reach CNNs more often than CNN stickers reach
  ViTs (+11.8 pp [6.4, 18.0]); the gap stays positive whichever model is left out, but without ConvNeXt-T or DeiT-S
  its CI includes zero (`results/tables/stats_asymmetry_loo.csv`).
* **Ensembles close most of the CNN-ViT gap** ([matrix with ensemble rows](report/figures/transfer_matrix_all.png)).
  A sticker trained on 4 CNNs fools the 3 ViTs 54.2% of the time (single CNN: 12.4%, +41.8 pp [39.0, 44.3]); one
  trained on 3 ViTs fools the 4 CNNs 70.2% (single ViT: 24.3%, +45.9 pp [38.9, 51.6]). On the 13 models no ensemble
  saw (recipe twins and zoo), a mixed ResNet-50 + DenseNet-121 + ViT-B/16 + DeiT-S sticker averages 82.6%, ahead of the
  CNN ensemble (+3.8 pp [1.9, 5.4]) and the ViT ensemble (+11.7 pp [9.8, 13.4]).
* **Within an architecture, the training recipe decides which models a sticker fools** ([recipe matrix](report/figures/recipe_transfer_matrix.png)).
  The same ResNet-50 trained with the timm A1 recipe makes stickers that fool the classic ResNet-50 only 0.7%
  [0.4, 1.0] but ConvNeXt-T 25.3% [21.9, 28.7] (difference +24.6 pp [21.4, 27.8]). Classic ResNet-50 stickers fool
  the A1 ResNet-50 more than they fool ConvNeXt-T (+29.5 pp [25.6, 32.9]). The transformer twin agrees: ViT-S trained
  with AugReg makes stickers that fool ViT-B/16 (also AugReg) 76.8% but DeiT-S (ViT-S's architecture and data, another
  recipe) only 23.7% (+53.1 pp [50.6, 55.3]). Across architectures a shared recipe is not enough: A1 stickers fool
  the timm-trained EfficientNet-B0 less often than classic ResNet-50 stickers do (3.5% vs 15.1%).
* **Eleven ResNet-50s split by recipe lineage** ([zoo figure](report/figures/zoo_resnet50_targets.png)). A1 stickers
  fool the other timm-recipe ResNet-50s (RandAugment, A2, A3, D) 32.1 pp [27.8, 35.9] more often than the
  classic-recipe ones (Gluon, AugMix, semi-supervised YFCC100M and Instagram-1B); classic ResNet-50 stickers do the
  opposite (-10.9 pp [-16.2, -5.5]). The split is not the loss: the RandAugment model uses cross-entropy like the
  classic ones. ImageNet-22k pretraining does move ConvNeXt-T out of its group (its ImageNet-1k twin's stickers fool it
  13.5%), while the ImageNet-21k ViT-S stays with its recipe (ViT-S AugReg stickers: 55.5%).
* **Architecture diversity beats recipe diversity in ensembles** ([figure](report/figures/ensembles_recipe_vs_arch.png)).
  On five models neither saw, a ResNet-50 x 3 recipes ensemble transfers 16.1 pp [10.5, 20.9] worse than ResNet-50 +
  DenseNet-121 + EfficientNet-B0, almost all of it on the ViTs; both beat a single ResNet-50 (+15.9 and +32.0 pp).
  One arch3 seed reached 94.7% white-box validation success on EfficientNet-B0, below our 95% target; the test-split
  mean over seeds is 95.5%.
* **Low-frequency stickers do not transfer better** ([E4](report/figures/e4_lowres.png)). This was our own idea, and
  the result is negative. Optimizing at r = 16 or 32 and upsampling lowers transfer from ResNet-50 to the other
  architectures (r = 16: -10.9 pp [-14.8, -7.3]; r = 32: -8.9 pp [-13.6, -4.0]); for ViT-B/16 the effect is within
  seed noise (r = 32: +3.8 pp [-16.6, 21.7]). The mixed 4-model ensemble confirms it with tight CIs: on the three main
  models outside it, r = 32 loses 20.2 pp [18.1, 22.4] and r = 16 loses 43.9 pp [41.8, 46.0]. At r = 8 and below a sticker cannot even fool its own model reliably
  (at most 39.6%).
* **Failure analysis** ([figure](report/figures/failure_analysis.png)). White-box failures concentrate on large,
  distinctive objects (bearskin 59.5%, half track, balloon, slot machine, vehicles), and 85% of failures keep the
  true label. Transferred stickers succeed 1.5-2.35x more often on images the target model already gets wrong when
  clean, and near misses go to small round or shiny objects (bubble, thimble, buckle, perfume), not to appliances.
* **What predicts transfer?** ([figure](report/figures/transfer_predictors.png)). Over 190 directed pairs (10
  single-model sticker sources x 19 targets), only feature similarity has a CI that excludes zero (linear CKA, Spearman
  0.29 [0.03, 0.49]). Same family (0.28 [-0.05, 0.58]) and same architecture (0.27 [-0.00, 0.54]) are less consistent,
  and clean error consistency (0.04 [-0.15, 0.25]) and gradient alignment at a grey sticker (0.08 [-0.04, 0.20]) do
  not predict transfer, although the alignment is measured reliably (median split-half cosine 0.94).
* **Simple input defenses** ([E6](report/figures/e6_defenses.png)). On the 21 E3 stickers, transfer success falls
  from 21.6% to 12.3% under JPEG quality 50, 0.6% under Gaussian blur (sigma 2) and 1.6% under Local Gradient
  Smoothing (Naseer et al., 2019), but blur sigma 2 also cuts clean top-1 from 67.9% to 51.2%, while LGS costs 6.7 pp.
  White-box stickers survive JPEG q50 67.4% of the time, unevenly: ResNet-50 and DenseNet-121 stickers keep 97-98%,
  ConvNeXt-T stickers 34.3% and Swin-T stickers 6.3%. Survival tracks the source model more than the sticker's
  high-frequency content: across the 21 stickers only blur sigma 2 has a CI that excludes zero
  (Spearman -0.73 [-0.95, -0.30]).
* **Printed stickers (E5)** ([examples](report/figures/e5_examples.png), [every sticker and model](report/figures/e5_physical.png)).
  Seven printed stickers (A-C: seed-0 full-resolution ResNet-50, ViT-B/16, DeiT-S; D, E: r = 16 ResNet-50, ViT-B/16;
  F: toaster photo; G: noise), six objects, two distances, two angles: 192 phone photos, each scored by the seven main
  models. Printed stickers fool their own model in 22 of 120 photos (21 of 60 close-ups, 1 of 60 far ones) but the
  other models in 4 of 720, and the controls in 0 of 504. Low-frequency stickers do not survive printing better (11 vs
  7 of 48 photos on their source models, Fisher's exact p = 0.43). Successes come where the sticker fills about its
  trained 10% of the model's 224-pixel centre crop. The A and B prints were swapped when the photos were named;
  `scripts/classify_photos.py` maps them back. A live [webcam demo](https://drive.google.com/file/d/1Lh_-BtVyjleVj59PQlhkv2W0RNEEl8mM/view)
  shows ResNet-50 switching from ballpoint to toaster when sticker D is added.
* **Where the models look** ([examples](report/figures/attention_examples.png)). On 200 test images per model, the
  sticker (10% of the image) holds 43-49% of the toaster Grad-CAM mass on the four CNNs and 13-16% of the attention
  rollout mass on ViT-B/16 and DeiT-S, about the same whether or not it fools the model (transferred stickers: 43.1% vs
  45.6% with Grad-CAM, 14.3% vs 13.4% with rollout).

## Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate     # or python3.12 -m venv .venv
uv pip install -r requirements.txt && uv pip install -e .     # or pip install ...
pytest                                                        # 34 tests, CPU only, a few seconds
```

Data: [ImageNetV2 matched-frequency](https://github.com/modestyachts/ImageNetV2) (Recht et al., 2019), 10 images for each
of the 1,000 ImageNet classes. The first run downloads it (1.26 GB, SHA-256 checked) into `data/` and caches preprocessed
tensors in `data/cache/` (1.4 GB). Each class is split 6 / 1 / 3 into train (patch optimization), val (early stopping)
and test (every reported number); the split is committed in `splits/imagenetv2_seed0.json`.

Models (timm weights from the Hugging Face hub, downloaded on first use; `src/advpatch/models.py` lists the exact ids,
and its `RECIPE_NOTES` gives each recipe):

| Group (`--models`) | Models | Used as |
|---|---|---|
| `all` (main) | ResNet-50, DenseNet-121, ConvNeXt-T, EfficientNet-B0 (CNNs); ViT-B/16, DeiT-S, Swin-T (ViTs) | sticker sources and targets |
| recipe twins (`all10` = main + these) | ResNet-50 with the torchvision 2021 and timm A1 recipes; ViT-S/16 AugReg (DeiT-S's architecture and data) | sources and targets |
| `zoo` | ResNet-50 RA, AugMix, Gluon, A2, A3, D, SSL (YFCC100M), SWSL (IG-1B); ViT-S AugReg IN-21k; ConvNeXt-T IN-22k | targets only |

All models get the same preprocessed pixels (resize 256, centre crop 224) and apply their own normalization inside
`NormalizedModel`, so a sticker is rendered once and identical pixels reach every model.

## Reproduce

Each experiment script trains its stickers (skipping ones that exist), evaluates them and writes `runs/eval/<exp>.json`
plus an `.npz` of per-image predictions. The trained stickers and all evaluation files are committed, so the figures
and statistics can be rebuilt without a GPU:

```bash
PYTHONPATH=src python scripts/make_figures.py        # every figure in report/figures, tables in results/tables
PYTHONPATH=src python scripts/stats.py               # bootstrap CIs, transfer predictors, frequency vs transfer
PYTHONPATH=src python scripts/failure_analysis.py    # per-class failures, uncertainty ratio, near misses
PYTHONPATH=src python scripts/build_notebook.py      # re-executes notebooks/results.ipynb from the same functions
```

| Result | Command | Figure |
|---|---|---|
| Clean accuracy | `python -m advpatch.evaluate --models all --out runs/eval/clean_test.json` | `results/tables/clean_accuracy.csv` |
| E1: invisible-noise baseline (PGD x 3 seeds, MI-FGSM, DI-FGSM; 7x7) | `bash scripts/run_e1.sh` | `e1_noise_transfer.png` |
| E2: size sweep + controls | `bash scripts/run_e2.sh` | `e2_size_sweep.png` |
| E3: 7x7 transfer, 3 seeds | `bash scripts/run_e3.sh` (ensembles: `ENSEMBLES="cnn4 vit3 mix4"`) | `e3_transfer_matrix.png` |
| Ensemble stickers on the 13 recipe-twin and zoo models | `python -m advpatch.evaluate --patches runs/patches/e3/{cnn4,vit3,mix4}_*/patch.pt --models resnet50_tv2,resnet50_a1,vit_s_augreg,resnet50_ra,resnet50_am,resnet50_gluon,resnet50_a2,resnet50_a3,resnet50_d,resnet50_ssl,resnet50_swsl,vit_s_augreg21k,convnext_t_22k --skip-clean --out runs/eval/e3__ensembles_more.json` | `transfer_matrix_all.png` |
| Recipe twins and recipe ensembles | `bash scripts/run_recipe.sh` (`VARIANTS="vit_s_augreg rec3 arch3"` for the second pair and the ensembles) | `recipe_transfer_matrix.png`, `ensembles_recipe_vs_arch.png` |
| E4: low-frequency stickers | `bash scripts/run_e4.sh` | `e4_lowres.png` |
| ResNet-50 zoo | `bash scripts/run_zoo.sh` | `zoo_resnet50_targets.png` |
| CKA + gradient alignment | `bash scripts/run_alignment.sh` | `transfer_predictors.png` |
| E6: JPEG / blur / LGS defenses against the E3 stickers | `bash scripts/run_e6.sh` (`SEEDS="0"` for seed 0 only) | `e6_defenses.png` |
| Printable sticker sheet (E5) | `python scripts/make_print_sheet.py` | `report/print/stickers_letter.pdf` |
| E5: score the 192 photos in `results/physical/` | `PYTHONPATH=src python scripts/classify_photos.py --photos results/physical` (add `--from-predictions results/tables/e5_physical_predictions.csv` to redraw without the models) | `e5_examples.png`, `e5_physical.png` |
| Saliency inside the sticker (Grad-CAM, attention rollout) | `PYTHONPATH=src python scripts/run_attention.py` | `attention_examples.png` |
| Live webcam demo (needs a camera; optional) | `PYTHONPATH=src python scripts/webcam_demo.py --model resnet50` (`--record out.mp4` to save) | - |

Single runs:

```bash
# Train a 10%-area toaster sticker against ResNet-50 (full resolution), or against an ensemble at 16x16 parameters
python -m advpatch.train_patch --sources resnet50 --scale 0.10 --seed 0 --out runs/patches/e2/resnet50_s0.10_full_seed0
python -m advpatch.train_patch --sources resnet50,vit_b16 --scale 0.10 --res 16 --seed 0 --out runs/patches/e4/mix_r16_seed0

# Evaluate stickers on all seven main models at the fixed placements (2 per test image)
python -m advpatch.evaluate --patches runs/patches/e2/*/patch.pt --models all --out runs/eval/e2.json
```

**Compute.** Every run is seeded and records its device and package versions in its JSON.

| Part | Hardware | Time |
|---|---|---|
| Single-model and recipe stickers (E2, E3, E4, recipe twins, rec3/arch3), their evaluation, the zoo, CKA and gradient alignment | 16 GB Apple-silicon Mac (PyTorch MPS) | per sticker about 8 min for ResNet-50, 6-7 min for DeiT-S or ViT-S, 21 min for ViT-B/16 and 19-24 min for a three-model ensemble (arch3, rec3); about 5 min to score 9 stickers on one model |
| CNN/ViT/mixed ensemble stickers (cnn4, vit3, mix4; E4 mix4 sweep) and their evaluation on the 7 main models | NYU HPC, one A100 per job (`scripts/hpc/`) | 2-3 min per ensemble sticker |
| E1 noise baseline and E6 defenses | Google Colab, NVIDIA L4 | about 40 min (E1) and 1.2 h (E6) |
| E5 photo scoring and the saliency maps | Apple-silicon Mac (PyTorch MPS) | a few minutes each |
| Figures, statistics, failure analysis, tests | CPU | under 2 min in total |

`scripts/hpc/bundle.sh` packs code and splits; `bootstrap.sh` builds a Singularity overlay and submits `jobs.txt`;
`collect.sh` packs the results. On an A100 pass `--batch-size 250` to `evaluate`.

## Method in brief

* **Sticker rendering** (`src/advpatch/patch.py`): differentiable `affine_grid`/`grid_sample` pasting with random area
  (±20%), rotation (±22.5°), position (always fully inside the image) and mild brightness/contrast jitter during training:
  Expectation over Transformation (Athalye et al., 2018).
* **Training** (`src/advpatch/train_patch.py`): Adam (lr 0.05, cosine decay) on the mean cross-entropy toward class 859
  over the source models, 1,000 steps of 32 images (validation every 200); the best sticker on the validation split
  (source models only) is kept. `--res r` optimizes r x r parameters and upsamples them bilinearly (E4).
* **Evaluation** (`src/advpatch/evaluate.py`): targeted success = fraction of (test image, placement) pairs classified as
  toaster, over the 2,997 test images that are not toasters, 2 seeded placements each; identical placements for every
  sticker of a given size and every model.
* **Baselines and defenses** (`src/advpatch/attacks.py`, `src/advpatch/defenses.py`): E1 crafts untargeted L-inf
  noise (PGD, MI-FGSM, DI-FGSM from torchattacks; eps 4/255, step 1/255, 10 steps) on the first test image of each
  class and scores it on all seven models. E6 applies JPEG (q75, q50), Gaussian blur (sigma 1, 2) or Local Gradient
  Smoothing to the stickered test images before classification.
* **Printed stickers and saliency** (`scripts/classify_photos.py`, `src/advpatch/viz.py`, `scripts/run_attention.py`):
  E5 classifies phone photos with the same resize-and-centre-crop as the test images. Saliency is the share of positive
  toaster-targeted Grad-CAM (Selvaraju et al., 2017; CNNs) or class-token attention rollout (Abnar and Zuidema, 2020;
  ViT-B/16, DeiT-S) inside the sticker, for each model's own seed-0 sticker and one transferred sticker.
* **Statistics** (`scripts/stats.py`): 95% CIs from a two-level bootstrap (resample seeds, then images; 2,000 draws).
  Contrasts resample images jointly, because every sticker is scored on the same images and placements.
* **Model similarity** (`src/advpatch/alignment.py`): gradient alignment (Demontis et al., 2019) of log p(toaster)
  with respect to a grey sticker, summed over all test placements, and linear CKA (Kornblith et al., 2019) of
  penultimate features; error consistency (Geirhos et al., 2020) from the clean predictions.

## Repository layout

```
src/advpatch/   data.py models.py patch.py train_patch.py evaluate.py alignment.py attacks.py (E1) defenses.py (E6)
                viz.py (Grad-CAM, attention rollout) utils.py
scripts/        run_e1/e2/e3/e4/e6/recipe/zoo/alignment.sh, ensembles.sh, make_figures.py, stats.py,
                failure_analysis.py, make_controls.py, make_print_sheet.py, build_notebook.py, hpc/ (NYU cluster jobs),
                classify_photos.py (E5), run_attention.py (saliency), webcam_demo.py
tests/          test_patch.py test_analysis.py test_attacks_defenses.py test_viz_e5.py
notebooks/      results.ipynb (executed: every figure and headline table from the committed results)
vedant/         E1/E6 index, the Colab notebook used for those runs, draft report sections
splits/         imagenetv2_seed0.json
runs/           patches/<exp>/<sticker>/ (patch.png, patch.pt, meta.json, train.json), eval/ (JSON + per-image .npz), logs/
report/         figures/, print/ (printable stickers)
results/        tables/ (the CSV behind every figure and statistic), physical/ (the 192 E5 photos)
```

## Acknowledgments

Code written with help from Claude Code (Anthropic) and, for the E5, saliency and webcam code, OpenAI Codex; all
results were checked by the team. Pretrained models from
[timm](https://github.com/huggingface/pytorch-image-models); baseline attacks from
[torchattacks](https://github.com/Harry24k/adversarial-attacks-pytorch). Data: ImageNetV2 (Recht et al., 2019).

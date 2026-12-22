# Team guide: who does what, Dec 20 to 22

> Historical: the plan we worked from on Dec 20. Every experiment below is finished; the final results are in the
> [README](README.md#results), [`results/tables/`](results/tables) and the executed [notebook](notebooks/results.ipynb).

Project 3 (NYU DL Fall 2026), topic 8 "adversarial stickers". **Due Tue Dec 22, 11:59 pm**: one PDF report (max 8
pages including citations) uploaded to Brightspace by one of us, plus this repo, which must reproduce every number.

## Where things stand (Dec 20)

The core library, tests and the main experiments are done or running:

* **E2 size sweep:** our toaster sticker fools its own model on 98-100% of test images from 10% of the image upward,
  while a real toaster photo or noise of the same size almost never does. [Figure](report/figures/e2_size_sweep.png)
* **E3 transfer matrix:** stickers made on one model fool other models far less, and the pattern is **not** "CNN vs
  ViT": classic CNNs fool each other (47-62%), ConvNeXt-T and Swin-T only fool each other, and DeiT-S stickers transfer
  most broadly. [Figure](report/figures/e3_transfer_matrix.png) (seed 0; the 3-seed version lands Dec 20 morning)
* **E4 low-frequency stickers (our idea)** and a **recipe study** (same ResNet-50 trained with 3 recipes) are running.

## Setup (10 minutes plus a 1.3 GB download)

```bash
git clone https://github.com/ebbynav/nyu-dl-project3-adversarial-stickers.git && cd nyu-dl-project3-adversarial-stickers
uv venv --python 3.12 .venv && source .venv/bin/activate      # or: python3.12 -m venv .venv
uv pip install -r requirements.txt && uv pip install -e .      # or: pip install ...
pytest                                                         # 16 tests, ~1 s
python -m advpatch.evaluate --models resnet50 --limit 200 --out /tmp/check.json   # downloads ImageNetV2 on first use
```

Everything runs on a Mac (Apple GPU), Colab or any CUDA GPU. The library picks the device itself.

## The library in 15 lines

```python
import torch
from advpatch.data import load_split_tensors, to_float, TOASTER          # TOASTER = 859
from advpatch.models import load_model, get_device, MAIN_MODELS, DISPLAY  # MAIN_MODELS = the 7 models
from advpatch.patch import load_patch, apply_patch
from advpatch.evaluate import fixed_placements, EVAL_SEED

device = get_device()                                   # cuda, then mps, then cpu
images, labels = load_split_tensors("test")             # uint8 3000x3x224x224, int64 labels (3 per class)
keep = labels != TOASTER
images, labels = images[keep], labels[keep]             # 2,997 images, as in every reported number
model = load_model("vit_b16", device)                   # takes float pixels in [0, 1]; normalizes inside
patch, meta = load_patch("runs/patches/e3/resnet50_s0.10_full_seed0/patch.pt")   # 3x71x71 in [0, 1]
placements = fixed_placements(len(images), 2, meta["scale"], EVAL_SEED, 22.5)    # the placements we report
x = apply_patch(to_float(images[:32], device), patch.to(device), placements[:32])
fooled = model(x).argmax(1) == TOASTER
mask = apply_patch(torch.zeros_like(x), torch.ones_like(patch).to(device), placements[:32])  # sticker pixels
```

All seven models get the same pixels, so comparisons across models are fair. Please keep that property: load models with
`load_model` and do any preprocessing in pixel space.

## Vedant: E1 (noise baseline) and E6 (defenses)

**E1: does invisible adversarial noise transfer between CNNs and ViTs?** This reproduces Mahmood et al. (ICCV 2021)
and is the baseline that the sticker transfer is compared with.

* Images: the first test image of each class, toaster excluded (999 images).
* Attacks (`torchattacks`, already installed): `PGD(model, eps=4/255, alpha=1/255, steps=10, random_start=True)`,
  `MIFGSM(..., decay=1.0)`, `DIFGSM(..., diversity_prob=0.5)`, all untargeted, crafted on each of the 7 models.
* Metric: for every (source, target) pair, **the share of images the target classifies correctly when clean that it
  misclassifies after the attack**. The diagonal is white-box.
* Seeds: `torch.manual_seed(seed)` before each attack, seeds 0, 1, 2 for PGD (a random start); one seed is fine for
  MI/DI if time is short.
* Deliverables:
  * `src/advpatch/attacks.py` and `scripts/run_e1.sh`;
  * `runs/eval/e1.json` with `{"config": ..., "results": {attack: {source: {target: rate}}}}`;
  * a 7x7 heatmap per attack, in the same style as `fig_e3_transfer` in `scripts/make_figures.py` (add a
    `fig_e1_noise_transfer` function there).
* Cost: about 5 minutes per source model on a GPU, ViT-B/16 the slowest.

**E6 (stretch): cheap defenses against the stickers.**

* Take the E3 stickers (`runs/patches/e3/*_full_seed*`) and the same placements.
* Apply a defense to the **patched image** before the model:
  * JPEG compression at quality 75 and 50 (`torchvision.io.encode_jpeg` / `decode_jpeg` on uint8);
  * Gaussian blur with sigma 1 and 2 pixels;
  * optionally, Local Gradient Smoothing (Naseer et al., WACV 2019).
* Report the success rate with and without each defense, and each defense's cost in clean accuracy.
* Deliverables:
  * `src/advpatch/defenses.py` and `scripts/run_e6.sh`;
  * `runs/eval/e6.json`;
  * one bar chart in `make_figures.py`.

**Report:** the E1 and E6 paragraphs (method plus result), half a page each.

## Dhanush: E5 (physical world) and attention maps

**E5: do the stickers still work when printed and photographed?** This is the fun part, and it tests our low-frequency
idea in the real world.

* **Print:** `report/print/stickers_letter.pdf` (2 pages, 7 stickers A-G, 8 cm each). Print at **100% / actual size**,
  check the 5 cm bar with a ruler, and cut along the dashed lines.
  * The key is `report/print/stickers.csv`. A-C are full-resolution stickers (made on ResNet-50, ViT-B/16 and DeiT-S).
  * D-E are low-frequency stickers. F is a real toaster photo and G is noise (the two controls).
  * Re-run `python scripts/make_print_sheet.py` if we add stickers later.
* **Photograph** with one phone, fixed lighting and a plain background, in a roughly square frame:
  * 6 everyday objects with ImageNet classes (e.g. mug, banana, keyboard, shoe, water bottle, remote);
  * each object with no sticker, then with each of A-G lying next to it;
  * 2 distances: near, where the sticker fills about 10% of the frame, and far, about 5%;
  * 2 angles: facing the camera and tilted about 45 degrees.
  * That makes 6 x 8 x 2 x 2 = 192 photos. Name them `{object}_{none|A..G}_{near|far}_{0|45}.jpg`.
  * Keep the originals in `data/physical/` (git-ignored) and commit 448-px copies to `results/physical/`.
* **Classify:** write `scripts/classify_photos.py`.
  * Use `advpatch.data.preprocess(path)` to resize to 256 and center-crop to 224, exactly as for our test images.
  * Run all 7 models and write `results/tables/e5_physical_predictions.csv` with the columns photo, object, sticker,
    distance, angle, model, top1, top1_name, is_toaster, p_toaster.
  * Get class names from `timm.data.ImageNetInfo().index_to_description(i)`.
  * Add a summary table (success per sticker x model) and one figure.
* **Webcam demo:** `scripts/webcam_demo.py --model resnet50`, OpenCV, showing the live top-5 labels. Record a short
  clip of a sticker turning a scene into "toaster" for the presentation.

**Attention maps (failure analysis): do stickers hijack where the model looks?**

* Use Grad-CAM for the CNNs (`pip install grad-cam`; acknowledge it in the report) and attention rollout (Abnar and
  Zuidema, 2020) for ViT-B/16 and DeiT-S. For rollout, call `timm.layers.set_fused_attn(False)` before creating the
  model, so attention weights can be hooked.
* Measure the **share of saliency inside the sticker**, using `mask` from the snippet above.
  * Compare stickers that fooled the model with ones that did not, and own-model with transferred stickers.
  * About 200 test images per case is enough.
* Deliverables:
  * `src/advpatch/viz.py`;
  * `report/figures/attention_examples.png` (a small grid);
  * `results/tables/attention_mass.csv`.

**Report:** the E5 and attention paragraphs, plus the figures.

## Abhinav (with Claude Code): E2-E4, recipe study, figures, report assembly

* E3 with 3 seeds and the ensemble stickers (CNN-only, ViT-only, mixed), each tested on held-out models.
* E4 low-frequency sweep.
* The recipe study: the same ResNet-50 trained with 3 recipes, to tell architecture from training recipe.
* Per-class failure analysis, `make_figures.py`, the README, the executed results notebook, and the report draft
  (intro, prior work, method, E2-E4 results, discussion).

## Rules of the road

* **Deadlines:**
  * results and figures pushed by **Mon Dec 21, 12:00**;
  * report sections by **Mon Dec 21, 20:00** (the Google Doc link will come in the group chat);
  * Tue Dec 22 is for proofreading, page count and making the repo public.
* **Git:**
  * work in your own new files where possible;
  * run `git pull --rebase` before every push;
  * don't commit `data/`, `.npz` prediction dumps, or photos larger than about 500 px.
* **Reproducibility:**
  * every script writes its config and seed into its JSON (use `advpatch.utils.run_metadata`);
  * every figure must be regenerable by `python scripts/make_figures.py`.
* **Acknowledgments:** the report must credit external code (torchattacks, grad-cam, timm) and LLM use. Note what you
  used, for example ChatGPT or Claude for code or writing.

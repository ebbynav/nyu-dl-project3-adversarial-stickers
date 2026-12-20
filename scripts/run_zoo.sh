#!/bin/bash
# Recipe zoo (targets only): does "the training recipe decides which models a sticker fools" hold beyond three
# ResNet-50s? Every single-model and recipe sticker is scored on more weights of architectures already in the study:
# eight more ResNet-50 recipes (RA, AugMix, Gluon, RSB A2/A3, D, semi-supervised YFCC100M, semi-weakly supervised
# IG-1B), ViT-S AugReg pre-trained on ImageNet-21k and ConvNeXt-T pre-trained on ImageNet-22k (advpatch.models.ZOO_MODELS).
# The older stickers are also scored on ViT-S AugReg (ImageNet-1k), DeiT-S's twin from the recipe study.
# One part file per target model (runs/eval/zoo__<model>.json, with that model's clean accuracy), merged by
# make_figures.load("zoo"); an existing part file is skipped, so the script can be rerun after an interruption.
#   bash scripts/run_zoo.sh
#   EVAL_ARGS="--batch-size 250" bash scripts/run_zoo.sh     # A100
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
PY=${PY:-python}
SCALE=${SCALE:-0.10}
TARGETS=${TARGETS:-"vit_s_augreg resnet50_ra resnet50_am resnet50_gluon resnet50_a2 resnet50_a3 resnet50_d resnet50_ssl resnet50_swsl vit_s_augreg21k convnext_t_22k"}

# Single-model stickers only (named explicitly, so ensemble stickers arriving from HPC mid-run cannot make the
# sticker set differ between targets).
old=()
for name in resnet50 densenet121 convnext_t effnet_b0 vit_b16 deit_s swin_t; do
    old+=(runs/patches/e3/${name}_s${SCALE}_full_seed*/patch.pt)
done
old+=(runs/patches/recipe/resnet50_tv2_s${SCALE}_full_seed*/patch.pt runs/patches/recipe/resnet50_a1_s${SCALE}_full_seed*/patch.pt)
new=(runs/patches/recipe/vit_s_augreg_*/patch.pt runs/patches/recipe/rec3_*/patch.pt runs/patches/recipe/arch3_*/patch.pt)
echo "${#old[@]} older stickers, ${#new[@]} new stickers"
for target in $TARGETS; do
    out=runs/eval/zoo__${target}.json
    if [ -f "$out" ]; then echo "skip $out"; continue; fi
    patches=("${old[@]}")
    # the new stickers were already scored on vit_s_augreg (runs/eval/recipe__extra.json)
    [ "$target" != vit_s_augreg ] && patches+=(${new[@]+"${new[@]}"})
    # shellcheck disable=SC2086
    $PY -m advpatch.evaluate --patches "${patches[@]}" --models "$target" --out "$out" ${EVAL_ARGS:-}
done

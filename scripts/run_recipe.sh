#!/bin/bash
# E3b (controlled): architecture or training recipe? Seed-0 E3 transfer clustered by lineage rather than by
# CNN vs ViT, and ConvNeXt-T / Swin-T (heavy DeiT-style recipes) formed their own cluster. Here the architecture
# is held fixed and only the training recipe changes. Pair 1 (ResNet-50):
#   resnet50      torchvision original (90 epochs, crop + flip)
#   resnet50_tv2  torchvision 2021 recipe (600 epochs, TrivialAugment, mixup/cutmix, label smoothing, EMA)
#   resnet50_a1   timm "ResNet strikes back" A1 (600 epochs, RandAugment, mixup/cutmix, BCE loss)
# Pair 2 (ViT-S/16, ImageNet-1k only): deit_s (DeiT recipe) vs vit_s_augreg (AugReg recipe, Steiner et al. 2022).
# Ensembles (scripts/ensembles.sh): rec3 = the three ResNet-50 recipes; arch3 = ResNet-50 + DenseNet-121 + EffNet-B0,
# the matched control (three architectures, same member count).
#
# 1. Train 10%-area toaster stickers on each of VARIANTS (3 seeds; the main models' own are the E3 ones).
# 2. Evaluate the recipe stickers on the main models + modern ResNet-50s  -> runs/eval/recipe.json
# 3. Evaluate the E3 single-model stickers on the new models (+ clean)    -> runs/eval/recipe__e3_on_variants.json
#   bash scripts/run_recipe.sh                                  # pair 1, as first run
#   VARIANTS="vit_s_augreg rec3 arch3" TRAIN_ONLY=1 bash scripts/run_recipe.sh
#   EVAL_ONLY=1 EVAL_PATCHES="runs/patches/recipe/rec3_*/patch.pt ..." EVAL_OUT=runs/eval/recipe__extra.json \
#       EVAL_MODELS=all10 bash scripts/run_recipe.sh           # a subset into a part file (steps 2-3 skipped)
#   EVAL_ARGS="--batch-size 250" bash scripts/run_recipe.sh     # A100
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-1000}
SCALE=${SCALE:-0.10}
SEEDS=${SEEDS:-"0 1 2"}
VARIANTS=${VARIANTS:-"resnet50_tv2 resnet50_a1"}
MAIN="resnet50 densenet121 convnext_t effnet_b0 vit_b16 deit_s swin_t"

source scripts/ensembles.sh  # members <name>: ensemble name -> comma-separated models (bash 3.2-safe)

if [ "${EVAL_ONLY:-0}" != 1 ]; then
    for seed in $SEEDS; do
        for name in $VARIANTS; do
            out=runs/patches/recipe/${name}_s${SCALE}_full_seed${seed}
            if [ -f "$out/patch.pt" ]; then echo "skip $out"; continue; fi
            $PY -m advpatch.train_patch --sources "$(members "$name")" --scale "$SCALE" --seed "$seed" \
                --steps "$STEPS" --out "$out"
        done
    done
fi

[ "${TRAIN_ONLY:-0}" = 1 ] && exit 0
# shellcheck disable=SC2086
if [ -n "${EVAL_PATCHES:-}" ]; then
    $PY -m advpatch.evaluate --patches $EVAL_PATCHES --models "${EVAL_MODELS:-all10}" \
        --out "${EVAL_OUT:?set EVAL_OUT with EVAL_PATCHES}" --skip-clean ${EVAL_ARGS:-}
    exit 0
fi
# shellcheck disable=SC2086
$PY -m advpatch.evaluate --patches runs/patches/recipe/*/patch.pt --models all9 --out runs/eval/recipe.json \
    --skip-clean ${EVAL_ARGS:-}

e3=()
for seed in $SEEDS; do
    for name in $MAIN; do
        f=runs/patches/e3/${name}_s${SCALE}_full_seed${seed}/patch.pt
        [ -f "$f" ] && e3+=("$f")
    done
done
# shellcheck disable=SC2086
$PY -m advpatch.evaluate --patches "${e3[@]}" --models "$(echo $VARIANTS | tr ' ' ',')" \
    --out runs/eval/recipe__e3_on_variants.json ${EVAL_ARGS:-}

#!/bin/bash
# E3b (controlled): architecture or training recipe? Seed-0 E3 transfer clustered by lineage rather than by
# CNN vs ViT, and ConvNeXt-T / Swin-T (heavy DeiT-style recipes) formed their own cluster. Here the architecture
# is held fixed (ResNet-50) and only the training recipe changes:
#   resnet50      torchvision original (90 epochs, crop + flip)
#   resnet50_tv2  torchvision 2021 recipe (600 epochs, TrivialAugment, mixup/cutmix, label smoothing, EMA)
#   resnet50_a1   timm "ResNet strikes back" A1 (600 epochs, RandAugment, mixup/cutmix, BCE loss)
# 1. Train 10%-area toaster stickers on the two modern ResNet-50s (3 seeds; the original's are the E3 ones).
# 2. Evaluate those stickers on all nine models           -> runs/eval/recipe.json
# 3. Evaluate the E3 single-model stickers on the two new ResNet-50s (+ their clean accuracy)
#                                                          -> runs/eval/recipe__e3_on_variants.json
#   bash scripts/run_recipe.sh
#   EVAL_ARGS="--batch-size 250" bash scripts/run_recipe.sh     # A100
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-1000}
SCALE=${SCALE:-0.10}
SEEDS=${SEEDS:-"0 1 2"}
VARIANTS=${VARIANTS:-"resnet50_tv2 resnet50_a1"}
MAIN="resnet50 densenet121 convnext_t effnet_b0 vit_b16 deit_s swin_t"

if [ "${EVAL_ONLY:-0}" != 1 ]; then
    for seed in $SEEDS; do
        for name in $VARIANTS; do
            out=runs/patches/recipe/${name}_s${SCALE}_full_seed${seed}
            if [ -f "$out/patch.pt" ]; then echo "skip $out"; continue; fi
            $PY -m advpatch.train_patch --sources "$name" --scale "$SCALE" --seed "$seed" --steps "$STEPS" --out "$out"
        done
    done
fi

[ "${TRAIN_ONLY:-0}" = 1 ] && exit 0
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

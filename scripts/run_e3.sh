#!/bin/bash
# E3: the patch transfer matrix. One toaster patch per source model (7 models x 3 seeds) at 10% of the image,
# plus three ensembles trained jointly on several sources:
#   cnn4  = ResNet-50 + DenseNet-121 + ConvNeXt-T + EfficientNet-B0   (unseen: all three ViTs)
#   vit3  = ViT-B/16 + DeiT-S + Swin-T                                (unseen: all four CNNs)
#   mix4  = ResNet-50 + DenseNet-121 + ViT-B/16 + DeiT-S              (unseen: ConvNeXt-T, EffNet-B0, Swin-T)
# Every patch is evaluated on all seven models at the same placements.
#
#   bash scripts/run_e3.sh                                  # everything
#   SEEDS="0" ENSEMBLES="" bash scripts/run_e3.sh           # a quick first pass
#   EVAL_ARGS="--batch-size 250" bash scripts/run_e3.sh     # A100
# TRAIN_ONLY=1 skips the final evaluation, EVAL_ONLY=1 skips training (for parallel HPC jobs).
# EVAL_PATCHES (a glob) and EVAL_OUT evaluate a subset into a part file, e.g. runs/eval/e3__seeds12.json;
# make_figures.py merges runs/eval/e3.json with every runs/eval/e3__*.json (evaluation is deterministic).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-1000}
SCALE=${SCALE:-0.10}
SEEDS=${SEEDS:-"0 1 2"}
MODELS=${MODELS-"resnet50 densenet121 convnext_t effnet_b0 vit_b16 deit_s swin_t"}  # MODELS="" -> ensembles only
ENSEMBLES=${ENSEMBLES-"cnn4 vit3 mix4"}

source scripts/ensembles.sh  # members <name>: ensemble name -> comma-separated models (bash 3.2-safe)

train() {  # train <name> <seed>
    local out=runs/patches/e3/${1}_s${SCALE}_full_seed${2}
    if [ -f "$out/patch.pt" ]; then echo "skip $out"; return; fi
    $PY -m advpatch.train_patch --sources "$(members "$1")" --scale "$SCALE" --seed "$2" --steps "$STEPS" --out "$out"
}

if [ "${EVAL_ONLY:-0}" != 1 ]; then
    for seed in $SEEDS; do
        for name in $MODELS $ENSEMBLES; do train "$name" "$seed"; done
    done
fi

[ "${TRAIN_ONLY:-0}" = 1 ] && exit 0
# shellcheck disable=SC2086
$PY -m advpatch.evaluate --patches ${EVAL_PATCHES:-runs/patches/e3/*/patch.pt} --out "${EVAL_OUT:-runs/eval/e3.json}" \
    --skip-clean ${EVAL_ARGS:-}

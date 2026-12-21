#!/bin/bash
# E6: cheap defenses against the E3 stickers. JPEG (quality 75, 50), Gaussian blur (sigma 1, 2) and Local Gradient
# Smoothing are applied to the patched image before each of the 7 models; the same defenses on clean images give
# their cost in clean accuracy. 999 test images (first of each class) x the 2 E3 placements, so the "none" rows
# match runs/eval/e3.npz exactly. Writes runs/eval/e6.json and runs/eval/e6.npz; a rerun skips finished stickers.
#
#   bash scripts/run_e6.sh                                  # all 21 single-model E3 stickers (7 models x 3 seeds)
#   SEEDS="0" bash scripts/run_e6.sh                        # seed 0 only
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-"0 1 2"}
patches=()
for seed in $SEEDS; do
    for m in resnet50 densenet121 convnext_t effnet_b0 vit_b16 deit_s swin_t; do
        patches+=("runs/patches/e3/${m}_s0.10_full_seed${seed}/patch.pt")
    done
done
# shellcheck disable=SC2086
$PY -m advpatch.defenses --patches "${patches[@]}" --out "${OUT:-runs/eval/e6.json}" ${ARGS:-}

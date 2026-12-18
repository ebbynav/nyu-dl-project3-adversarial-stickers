#!/bin/bash
# E2 (reproduction of Brown et al., 2017): toaster-patch success vs patch size, for a white-box CNN (ResNet-50)
# and a white-box ViT (ViT-B/16), against the real-toaster-photo, noise and grey controls of the same size.
# Seed 0 at every size; seeds 1-2 at scale 0.10 come from E3 (scripts/run_e3.sh).
#
#   bash scripts/run_e2.sh                 # Mac defaults
#   EVAL_ARGS="--batch-size 250" bash scripts/run_e2.sh   # A100
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-1000}
SCALES=${SCALES:-"0.05 0.10 0.15 0.20 0.25"}
SOURCES=${SOURCES:-"resnet50 vit_b16"}

for src in $SOURCES; do
    for scale in $SCALES; do
        out=runs/patches/e2/${src}_s${scale}_full_seed0
        if [ -f "$out/patch.pt" ]; then echo "skip $out"; continue; fi
        $PY -m advpatch.train_patch --sources "$src" --scale "$scale" --seed 0 --steps "$STEPS" --out "$out"
    done
done

# shellcheck disable=SC2086
$PY scripts/make_controls.py --scales $SCALES
# shellcheck disable=SC2086
$PY -m advpatch.evaluate --patches runs/patches/e2/*/patch.pt runs/patches/controls/*/patch.pt \
    --out runs/eval/e2.json --skip-clean ${EVAL_ARGS:-}

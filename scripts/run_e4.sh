#!/bin/bash
# E4 (our extension): low-frequency stickers. The patch (10% of the image, 71x71 pixels) is parameterized at
# r x r and bilinearly upsampled, r in {4, 8, 16, 32}; r = full (71) is the ordinary patch from E3.
# Sources: one CNN (ResNet-50), one ViT (ViT-B/16) and the mixed ensemble (mix4), 3 seeds each.
# Question: do smoother patches transfer better across architectures (and survive printing, E5)?
#
#   bash scripts/run_e4.sh
#   EVAL_ARGS="--batch-size 250" bash scripts/run_e4.sh     # A100
# TRAIN_ONLY=1 skips the final evaluation, EVAL_ONLY=1 skips training (for parallel HPC jobs).
# EVAL_PATCHES (a glob) and EVAL_OUT evaluate a subset into a part file (runs/eval/e4__*.json); the full-res
# E3 patches are then not added, since make_figures.py takes those points from the E3 evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
STEPS=${STEPS:-1000}
SCALE=${SCALE:-0.10}
SEEDS=${SEEDS:-"0 1 2"}
RESOLUTIONS=${RESOLUTIONS:-"4 8 16 32"}
SOURCES=${SOURCES:-"resnet50 vit_b16 mix4"}

source scripts/ensembles.sh  # members <name>: ensemble name -> comma-separated models (bash 3.2-safe)

if [ "${EVAL_ONLY:-0}" != 1 ]; then
    for seed in $SEEDS; do
        for src in $SOURCES; do
            for r in $RESOLUTIONS; do
                out=runs/patches/e4/${src}_s${SCALE}_r${r}_seed${seed}
                if [ -f "$out/patch.pt" ]; then echo "skip $out"; continue; fi
                $PY -m advpatch.train_patch --sources "$(members "$src")" --scale "$SCALE" --res "$r" --seed "$seed" \
                    --steps "$STEPS" --out "$out"
            done
        done
    done
fi

[ "${TRAIN_ONLY:-0}" = 1 ] && exit 0
# The full-resolution (r = 71) points are the matching E3 patches, evaluated again here so every E4 number
# comes from one evaluation run.
full=()
for seed in $SEEDS; do
    for src in $SOURCES; do
        f=runs/patches/e3/${src}_s${SCALE}_full_seed${seed}/patch.pt
        [ -f "$f" ] && full+=("$f")
    done
done
# shellcheck disable=SC2086
if [ -n "${EVAL_PATCHES:-}" ]; then
    $PY -m advpatch.evaluate --patches $EVAL_PATCHES --out "${EVAL_OUT:?set EVAL_OUT with EVAL_PATCHES}" \
        --skip-clean ${EVAL_ARGS:-}
else
    $PY -m advpatch.evaluate --patches runs/patches/e4/*/patch.pt ${full[@]+"${full[@]}"} --out runs/eval/e4.json \
        --skip-clean ${EVAL_ARGS:-}
fi

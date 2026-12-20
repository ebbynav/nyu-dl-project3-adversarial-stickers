#!/bin/bash
# Why do stickers transfer? Similarity of every pair of the 20 models (main, recipe and zoo), from
# src/advpatch/alignment.py: universal sticker-gradient alignment at a grey sticker over all 5,994 test
# image-placements (raw and 8x8-pooled, with split-half ceilings) and linear CKA of clean pre-logit features.
# scripts/stats.py relates these to the measured transfer.            -> runs/eval/alignment.json
#   bash scripts/run_alignment.sh
#   EVAL_ARGS="--batch-size 100" bash scripts/run_alignment.sh       # A100
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
# shellcheck disable=SC2086
$PY -m advpatch.alignment --models "${MODELS:-everything}" --out runs/eval/alignment.json ${EVAL_ARGS:-}

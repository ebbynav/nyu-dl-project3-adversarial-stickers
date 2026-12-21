#!/bin/bash
# E1: the invisible-noise baseline (Mahmood et al., ICCV 2021). Untargeted PGD (3 seeds), MI-FGSM and DI-FGSM
# (1 seed each) at eps = 4/255, 10 steps of 1/255, crafted on each of the 7 main models and scored on all 7.
# Writes runs/eval/e1.json ({"config", "results": {attack: {source: {target: fooling rate}}}, "per_seed", ...})
# and runs/eval/e1.npz (per-image predictions). A rerun resumes: finished (attack, seed, source) entries are skipped.
#
#   bash scripts/run_e1.sh
#   SEEDS="0" bash scripts/run_e1.sh                        # a quicker pass: one PGD seed
#   ARGS="--batch-size 100" bash scripts/run_e1.sh          # A100
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-"0,1,2"}
# shellcheck disable=SC2086
$PY -m advpatch.attacks --sources all --targets all --attacks pgd,mifgsm,difgsm --seeds "$SEEDS" --other-seeds 0 \
    --out "${OUT:-runs/eval/e1.json}" ${ARGS:-}

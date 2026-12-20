#!/bin/bash
# One command on NYU HPC: unpack the bundle made on the Mac by scripts/hpc/bundle.sh, build the environment once,
# and submit the training jobs in scripts/hpc/jobs.txt (the prep job first, the rest after it succeeds).
# In an Open OnDemand Jupyter terminal, in the folder where p3_bundle.tar was uploaded:
#
#   tar -xOf p3_bundle.tar scripts/hpc/bootstrap.sh | bash
#
# Later bundles can be unpacked over the same folder (they hold code only; results under runs/ are kept).
# SUBMIT=0 skips submission.
set -euo pipefail
BUNDLE=${BUNDLE:-$PWD/p3_bundle.tar}
if [ -z "${PROJ:-}" ]; then
    if [ -d "/scratch/$USER" ] && [ -w "/scratch/$USER" ]; then PROJ=/scratch/$USER/dl3; else PROJ=$HOME/dl3; fi
fi
echo "project folder: $PROJ"
mkdir -p "$PROJ"
tar -C "$PROJ" -xf "$BUNDLE"
cd "$PROJ"
mkdir -p runs/hpc
PROJ=$PWD bash scripts/hpc/setup_env.sh
if [ "${SUBMIT:-1}" = 1 ]; then bash scripts/hpc/resubmit.sh; fi
squeue --me
echo "progress: bash $PROJ/scripts/hpc/status.sh    results: bash $PROJ/scripts/hpc/collect.sh"

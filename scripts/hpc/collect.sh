#!/bin/bash
# Pack results for download: runs/patches, runs/eval (JSON and prediction arrays) and the job logs.
#   bash scripts/hpc/collect.sh     -> hpc_results_<MMDD-HHMM>.tar in the project folder
# Download it with the Open OnDemand file browser; on the Mac, `tar -xf hpc_results_*.tar` in the repo.
cd "$(dirname "$0")/../.."
out=hpc_results_$(date +%m%d-%H%M).tar
tar -cf "$out" runs/patches runs/eval runs/hpc 2>/dev/null
echo "$out: $(du -h "$out" | cut -f1)"

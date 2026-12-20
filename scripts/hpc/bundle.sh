#!/bin/bash
# On the Mac: code and the committed split, for NYU HPC (no data: the prep job downloads ImageNetV2 and the model
# weights on the cluster). No patches: the HPC jobs (jobs.txt) train and evaluate only the ensembles, which need none,
# and collect.sh then brings back only what the cluster made, so it can never overwrite a patch the Mac is writing.
#   bash scripts/hpc/bundle.sh    -> hpc_upload/p3_bundle.tar
# Upload it with the Open OnDemand file browser, then run bootstrap.sh (see that file).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p hpc_upload
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude='__pycache__' --exclude='*.egg-info' --exclude='*.npz' \
    -cf hpc_upload/p3_bundle.tar src scripts tests splits requirements.txt pyproject.toml README.md
echo "hpc_upload/p3_bundle.tar: $(du -h hpc_upload/p3_bundle.tar | cut -f1), $(tar -tf hpc_upload/p3_bundle.tar | wc -l | tr -d ' ') entries"

#!/bin/bash
# On the Mac: code, the committed split and every patch trained so far, for NYU HPC (no data: the prep job downloads
# ImageNetV2 and the model weights on the cluster).
#   bash scripts/hpc/bundle.sh    -> hpc_upload/p3_bundle.tar
# Upload it with the Open OnDemand file browser, then run bootstrap.sh (see that file).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p hpc_upload
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude='__pycache__' --exclude='*.egg-info' --exclude='*.npz' \
    -cf hpc_upload/p3_bundle.tar src scripts tests splits requirements.txt pyproject.toml README.md runs/patches
echo "hpc_upload/p3_bundle.tar: $(du -h hpc_upload/p3_bundle.tar | cut -f1), $(tar -tf hpc_upload/p3_bundle.tar | grep -c 'patch.pt$') patches"

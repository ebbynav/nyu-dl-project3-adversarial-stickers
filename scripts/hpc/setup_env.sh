#!/bin/bash
# One-time environment for job.sbatch: a CUDA Singularity image plus an ext3 overlay holding Miniconda, Python 3.12,
# requirements.txt and this package (editable). Follows the course's "Singularity with Conda" setup with the
# templates in /share/apps. Safe to re-run: finished steps are skipped. Called by bootstrap.sh.
set -euo pipefail
PROJ=${PROJ:-$PWD}
ENV=${ENV:-$PROJ/env}
mkdir -p "$ENV/hf"
if [ ! -f "$ENV/overlay.ext3" ]; then
    template=$(ls /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz 2>/dev/null \
               || ls /share/apps/overlay-fs-ext3/overlay-*GB*.ext3.gz | sort -V | tail -1)
    echo "overlay template: $template"
    cp "$template" "$ENV/overlay.ext3.gz"
    gunzip "$ENV/overlay.ext3.gz"
fi
if [ ! -e "$ENV/image.sif" ]; then
    image=$(ls /share/apps/images/cuda13*cudnn*ubuntu*.sif /share/apps/images/cuda12*cudnn*ubuntu2[24]*.sif 2>/dev/null | head -1 || true)
    [ -n "$image" ] || image=$(ls /share/apps/images/cuda*cudnn*ubuntu*.sif | sort -V | tail -1)
    echo "image: $image"
    ln -s "$image" "$ENV/image.sif"
fi
singularity exec --overlay "$ENV/overlay.ext3:rw" "$ENV/image.sif" /bin/bash -c '
set -e
if [ ! -d /ext3/miniconda3 ]; then
    cd /ext3
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p /ext3/miniconda3
    rm Miniconda3-latest-Linux-x86_64.sh
fi
[ -d /ext3/py312 ] || /ext3/miniconda3/bin/conda create -y -q -p /ext3/py312 -c conda-forge --override-channels python=3.12
cat > /ext3/env.sh <<"EOS"
#!/bin/bash
unset -f which
source /ext3/miniconda3/etc/profile.d/conda.sh
export PATH=/ext3/miniconda3/bin:$PATH
conda activate /ext3/py312
EOS
source /ext3/env.sh
cd "'"$PROJ"'"
pip install -q --no-cache-dir -r requirements.txt && pip install -q --no-cache-dir -e .
python -c "import torch, timm, torchattacks, advpatch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"timm\", timm.__version__)"
'
echo "environment ready in $ENV"

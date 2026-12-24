#!/bin/bash
# One separate environment that borrows PyTorch from house-tour (read only), so no existing env changes.
set -x; cd "$(dirname "$0")"; export PYTHONNOUSERSITE=1 HF_HOME=$PWD/weights/hf
[ -d venv ] || ~/miniconda3/envs/house-tour/bin/python -m venv --system-site-packages venv
. venv/bin/activate
echo -e "torch==2.5.1\ntorchvision==0.20.1\nnumpy<2" > pins.txt
cd repos
for r in facebookresearch/vggt ByteDance-Seed/Depth-Anything-3 yyfz/Pi3 facebookresearch/map-anything; do [ -d $(basename $r) ] || git clone -q --depth 1 https://github.com/$r; done
cd ..
pip install -q -c pins.txt "xformers==0.0.28.post3" --no-deps
pip install -q -c pins.txt -e repos/vggt; echo "vggt $?"
pip install -q -c pins.txt -e repos/Depth-Anything-3; echo "da3 $?"
pip install -q -c pins.txt plyfile huggingface_hub[hf_transfer] einops safetensors
pip install -q -c pins.txt -e repos/map-anything; echo "mapanything $?"
python - <<'P'
import torch;print('TORCH',torch.__version__,torch.cuda.is_available())
P
for m in depth-anything/DA3-GIANT-1.1 yyfz233/Pi3X facebook/map-anything; do python - "$m" <<'P'
import sys
from huggingface_hub import snapshot_download
try: print('WEIGHTS ok',sys.argv[1],snapshot_download(sys.argv[1],allow_patterns=['*.safetensors','*.json','*.pt']))
except Exception as e: print('WEIGHTS FAIL',sys.argv[1],repr(e)[:200])
P
done
echo SETUP DONE

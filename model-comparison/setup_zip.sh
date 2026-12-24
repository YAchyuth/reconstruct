#!/bin/bash
set -x; cd "$(dirname "$0")"; export PYTHONNOUSERSITE=1
[ -d repos/zipnerf-pytorch ] || git clone -q --depth 1 https://github.com/SuLvXiangXin/zipnerf-pytorch repos/zipnerf-pytorch
[ -d venv-zip ] || ~/miniconda3/envs/nerfstudio/bin/python -m venv --system-site-packages venv-zip
. venv-zip/bin/activate
B=$HOME/miniconda3/envs/house-tour-build
export CUDA_HOME=$B PATH=$B/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 CC=$B/bin/x86_64-conda-linux-gnu-gcc CXX=$B/bin/x86_64-conda-linux-gnu-g++
pip install -q torch_scatter -f https://data.pyg.org/whl/torch-2.4.0+cu124.html; echo "scatter $?"
grep -v -iE "^(torch|numpy|opencv)" repos/zipnerf-pytorch/requirements.txt > /tmp/zreq.txt; cat /tmp/zreq.txt
pip install -q --no-build-isolation ./repos/zipnerf-pytorch/extensions/cuda; echo "cuda ext $?"
pip install -q --no-deps --no-build-isolation -e repos/zipnerf-pytorch; echo "zipnerf $?"
python -c "import torch,_cuda_backend" ; echo "ext import $?"
venv-zip/bin/python -c "
from nerfstudio.configs.method_configs import all_methods as m
print('METHODS',[k for k in m if 'zip' in k])"
echo ZIP SETUP DONE

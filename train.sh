#!/bin/bash
# train.sh DATA_DIR OUT_DIR GPU STEPS MAX_SPLATS [extra trainer options]
# Trains a Gaussian splat from a COLMAP folder (images*/ and sparse/0/).
set -eu
data=$(realpath "$1"); out=$(realpath -m "$2"); gpu=$3; steps=$4; cap=$5; shift 5
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out/ply"
export PATH=$HOME/miniconda3/envs/house-tour/bin:$PATH PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu TORCH_HOME=$here/data/.torch
# Growth interval scales with run length, otherwise short runs never reach the splat limit.
refine=$(( 220 * steps / 30000 )); [ $refine -lt 50 ] && refine=50; [ $refine -gt 220 ] && refine=220
cd "$here/gsplat/examples"
exec python simple_trainer.py mcmc --data_dir "$data" --data_factor 2 --result_dir "$out/results" \
  --save_ply_path "$out/ply/splat.ply" --random_bkgd --eval_steps 30000 --save_steps 30000 \
  --disable_viewer --disable_video --mcmc_max_num_gaussians "$cap" --mcmc_refine_every $refine \
  --steps_scaler "$(python -c "print($steps/30000)")" "$@"

#!/bin/bash
# job.sh KIND ARGS... : one step of the comparison. Uses the GPU given in CUDA_VISIBLE_DEVICES.
set -eu; cd "$(dirname "$0")"; here=$PWD
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=$here/weights/hf HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TORCH_HOME=$here/weights/torch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
venv=$here/venv/bin/python; ht=$HOME/miniconda3/envs/house-tour/bin; ns=$HOME/miniconda3/envs/nerfstudio/bin; cm=$HOME/miniconda3/envs/colmap/bin/colmap
since(){ echo "scale=2; ($(date +%s) - $1) / 60" | bc; }
kind=$1; shift; t=$(date +%s)
case $kind in
ff) $venv cams_ff.py "$@" ;;
colmap-match)
  o=runs/colmap; rm -rf $o; mkdir -p $o
  $cm feature_extractor --database_path $o/db.db --image_path ../data/nyc/images --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --SiftExtraction.max_image_size 2000 --SiftExtraction.max_num_features 4096
  $cm exhaustive_matcher --database_path $o/db.db
  since $t > $o/match.min ;;
colmap-map)
  o=runs/colmap; mkdir -p $o/sparse; $cm mapper --database_path $o/db.db --image_path ../data/nyc/images --output_path $o/sparse
  $venv cams_colmap.py colmap $o/sparse $(echo "$(cat $o/match.min) + $(since $t)" | bc) ;;
glomap)
  o=runs/colmap; mkdir -p $o/glomap; cp $o/db.db $o/db-glomap.db
  LD_LIBRARY_PATH= $here/glomap-env/bin/glomap mapper --database_path $o/db-glomap.db --image_path ../data/nyc/images --output_path $o/glomap
  $venv cams_colmap.py glomap $o/glomap $(echo "$(cat $o/match.min) + $(since $t)" | bc) ;;
aliked) PATH=$ht:$PATH $ht/python cams_aliked.py; $venv cams_colmap.py aliked runs/aliked/best $(echo "$(cat runs/aliked/feat.min 2>/dev/null || echo 0) + $(since $t)" | bc) ;;
gs)     # gs NAME DATA STEPS CAP trainer-options...
  n=$1; d=$2; steps=$3; cap=$4; strat=$5; shift 5; o=runs/$n; rm -rf $o; mkdir -p $o/ply
  r=$(( 220 * steps / 30000 )); [ $r -lt 50 ] && r=50; [ $r -gt 220 ] && r=220
  opt="--disable_viewer --disable_video --random_bkgd"; [ $strat = mcmc ] && opt="$opt --mcmc_max_num_gaussians $cap --mcmc_refine_every $r"
  (cd gsplat/examples; TORCH_HOME=$here/weights/torch PATH=$ht:$PATH $ht/python simple_trainer.py $strat --data_dir $(realpath $here/$d) --data_factor 2 --result_dir $here/$o/results --save_ply_path $here/$o/ply/splat.ply \
     --eval_steps 30000 --save_steps 30000 --global_scale 0.3 --test_every 8 --steps_scaler $(python3 -c "print($steps/30000)") $opt "$@")
  m=$(since $t); k=$($ht/python -c "from plyfile import PlyData;print(len(PlyData.read('$o/ply/splat.ply')['vertex']))")
  $ht/python score_render.py $n $o/results/renders $m data=$(realpath $d) splats=$k
  rm -rf $o/results/ckpts $o/results/renders ;;
2dgs)
  o=runs/2dgs; rm -rf $o; mkdir -p $o
  (cd gsplat/examples; PATH=$ht:$PATH $ht/python simple_trainer_2dgs.py --data_dir $(realpath $here/../data/nyc) --data_factor 2 --result_dir $here/$o --test_every 8 --global_scale 0.3 --disable_viewer --eval_steps 30000 --save_steps 30000 "$@")
  $ht/python score_render.py 2dgs $o/renders $(since $t); rm -rf $o/ckpts $o/renders ;;
nerf)   # nerf NAME METHOD options...
  n=$1; meth=$2; shift 2; o=runs/$n; rm -rf $o
  PATH=$ns:$PATH $ns/ns-train $meth --data runs/data-nerf --output-dir $o --experiment-name x --timestamp t --vis tensorboard --steps-per-eval-image 1000000 --steps-per-eval-batch 1000000 --steps-per-eval-all-images 1000000 "$@"
  m=$(since $t)
  PATH=$ns:$PATH $ns/ns-render dataset --load-config $(echo $o/x/*/t/config.yml) --split test --rendered-output-names rgb --image-format png --output-path $o/render
  $ht/python score_render.py $n $o/render $m; rm -rf $o/render $o/x/*/t/nerfstudio_models ;;
nerf-score) # nerf-score NAME MINUTES : score a NeRF that is already trained
  n=$1; o=runs/$n
  PATH=$ns:$PATH $ns/ns-render dataset --load-config $(echo $o/x/*/t/config.yml) --split test --rendered-output-names rgb --image-format png --output-path $o/render
  $ht/python score_render.py $n $o/render $2; rm -rf $o/render $o/x/*/t/nerfstudio_models ;;
da3init) $venv init_da3.py ;;
zipnerf)
  n=$1; shift; o=$here/runs/$n; rm -rf $o; z=$here/venv-zip/bin; export PATH=$z:$HOME/miniconda3/envs/nerfstudio/bin:$PATH
  cd repos/zipnerf-pytorch
  python $(command -v ns-train) zipnerf --output-dir $o --experiment-name x --timestamp t --vis tensorboard --steps-per-eval-image 2500 --steps-per-eval-batch 1000000 --steps-per-eval-all-images 1000000 "$@" nerfstudio-data --data $here/runs/data-nerf
  m=$(since $t)
  python $(command -v ns-render) dataset --load-config $o/x/zipnerf/t/config.yml --split test --rendered-output-names rgb --image-format png --output-path $o/render
  cd $here; $ht/python score_render.py $n $o/render $m; rm -rf $o/render $o/x/zipnerf/t/nerfstudio_models ;;
esac

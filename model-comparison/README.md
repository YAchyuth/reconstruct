# Model comparison

Runs each method on the same apartment and scores it on the same 124 hidden photos. The results are in the main README and `docs/compare/`.

```bash
./setup.sh && ./setup_zip.sh            # models and environments (needs the house-tour and nerfstudio conda environments)
git clone https://github.com/samuelm2/gsplat && git -C gsplat checkout 2b9c536 && git -C gsplat apply ../../patches/gsplat-comparison.patch
git -C repos/zipnerf-pytorch apply ../../../patches/zipnerf.patch
python3 queue_worker.py 0               # one per GPU, plus "queue_worker.py cpu" for the camera solvers
python3 show.py                         # progress and scores
```

To run everything again, empty `status.json` (`{}`) first. The queue scores an already trained nerfacto-big; to train it, use
`["nerf", "nerfacto-big", "nerfacto-big", "--max-num-iterations", "100000", "--pipeline.model.camera-optimizer.mode", "off"]`.

| File | What it does |
|---|---|
| `queue.json`, `queue_worker.py` | The list of jobs, and the runner that works through it |
| `job.sh` | One step: find cameras, train or score |
| `cams_ff.py`, `fuse.py` | Runs VGGT, Depth Anything 3, Pi3X or MapAnything on groups of photos, then joins the groups |
| `cams_colmap.py`, `cams_aliked.py` | COLMAP and GLOMAP results; COLMAP with ALIKED + LightGlue |
| `init_da3.py` | Denser starting points for 3DGS from Depth Anything 3 |
| `score_render.py`, `results.json` | Scoring, and the scores |

COLMAP 3.13 runs from a conda environment called `colmap`, and GLOMAP from `glomap-env/`.

Methods: [VGGT](https://github.com/facebookresearch/vggt), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[Pi3](https://github.com/yyfz/Pi3), [MapAnything](https://github.com/facebookresearch/map-anything), [COLMAP](https://github.com/colmap/colmap),
[GLOMAP](https://github.com/colmap/glomap), [hloc](https://github.com/cvg/Hierarchical-Localization), [gsplat](https://github.com/samuelm2/gsplat),
[Nerfstudio](https://github.com/nerfstudio-project/nerfstudio), [zipnerf-pytorch](https://github.com/SuLvXiangXin/zipnerf-pytorch).

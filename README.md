# Whole-house tour

Turns photos of a home into a photorealistic 3D model you can walk through in a browser, and compares the methods for building it.

- `docs/`: the walkthrough of a New York apartment (990 photos, 7 rooms, guided tour)
- `docs/blender/`: the same apartment rebuilt in Blender, with a walkthrough of its own
- `docs/compare/`: every method side by side, with a slider against the real photo
- `model-comparison/`: the code and results behind that comparison
- `blender/`: the Blender file and the scripts that build it

## See it

- [Walk through the apartment](https://yachyuth.github.io/reconstruct/)
- [Walk through the Blender version](https://yachyuth.github.io/reconstruct/blender/) and [compare it with the photos](https://yachyuth.github.io/reconstruct/blender/compare/)
- [Compare the methods](https://yachyuth.github.io/reconstruct/compare/)

The photo-based walkthrough is about a 70 MB download, so the first load can take a moment. The Blender version is about 15 MB.

## Results

Scored on 124 photos that no method saw in training. PSNR and SSIM: higher is better. LPIPS: lower is better.

| Method | PSNR | SSIM | LPIPS | Training (one RTX 4090) |
|---|---|---|---|---|
| **3DGS + Depth Anything 3 start points, 60k steps** | **27.82** | **0.861** | **0.258** | 28 min |
| 3DGS (MCMC), 60k steps, used for the walkthrough | 27.78 | 0.860 | 0.268 | 26 min |
| 3DGS + Depth Anything 3 start points, 30k steps | 27.52 | 0.857 | 0.262 | 15 min |
| Zip-NeRF (community PyTorch version) | 27.48 | 0.822 | 0.324 | 80 min |
| COLMAP cameras + 3DGS | 27.40 | 0.855 | 0.281 | 12 min |
| GLOMAP cameras + 3DGS | 27.37 | 0.855 | 0.283 | 12 min |
| 3DGS (MCMC), 30k steps | 27.28 | 0.852 | 0.291 | 14 min |
| 3DGS (original) | 26.21 | 0.827 | 0.340 | 7 min |
| 2D Gaussian splatting | 25.56 | 0.824 | 0.346 | 12 min |
| nerfacto-big | 25.26 | 0.795 | 0.348 | 79 min |
| nerfacto | 25.22 | 0.761 | 0.430 | 7 min |
| ALIKED + LightGlue cameras + 3DGS | 24.97 | 0.812 | 0.343 | 12 min |
| Instant-NGP | 24.85 | 0.752 | 0.475 | 9 min |
| Pi3X cameras + 3DGS | 21.70 | 0.705 | 0.460 | 13 min |
| Depth Anything 3 cameras + 3DGS | 20.77 | 0.688 | 0.505 | 13 min |
| MapAnything cameras + 3DGS | 18.63 | 0.653 | 0.632 | 13 min |
| VGGT cameras + 3DGS | 18.38 | 0.651 | 0.630 | 13 min |

Rows named "... cameras + 3DGS" worked out the camera positions themselves. All other rows used the positions supplied with the dataset.

| Finding the cameras | Typical error | Within 5 cm and 2° | Time |
|---|---|---|---|
| COLMAP | 0.1 cm | 99.9% | 24 min |
| GLOMAP | 0.3 cm | 100% | 12 min |
| COLMAP + ALIKED + LightGlue | 0.9 cm | 77% | 30 min |
| Depth Anything 3 Giant | 3.6 cm | 69% | 2 min |
| Pi3X | 4.4 cm | 59% | 3 min |
| VGGT | 8.3 cm | 19% | 3 min |
| MapAnything | 10.2 cm | 18% | 3 min |

Limits: this is one apartment. The reference cameras came from COLMAP, which favors COLMAP-style methods. The four
feed-forward models cannot take 990 photos at once on 24 GB, so each ran on overlapping groups of 64 photos that
`fuse.py` joins. That joining step was improved after seeing an early Depth Anything 3 score, then applied equally to all four.
ALIKED + LightGlue compared fewer photo pairs than COLMAP and GLOMAP did.

## Rebuilt in Blender

The Blender version has the building and the furniture only. Rugs, books, pictures, electronics and other loose items are left out.
Open `blender/apartment.blend` in Blender 5.2 to edit or render it. It has lights and 15 cameras placed where real photos were taken.

- **Size.** Depth Anything 3 depth maps of 988 photos were fused into one mesh. The piano keyboard (1.22 m) set the scale, and the
  doors then came out at the standard 2.03 m.
- **Shape.** Walls, windows, trim and furniture are built by the scripts in `blender/` from sizes read off that mesh and the photos.
- **Light.** Cycles bakes daylight and lamps into light maps, so the browser only has to draw them.

Some parts are estimates: the backs of furniture, the inside of cabinets, and colors, which were matched by eye. The bathroom was barely
photographed, so its door is closed.

To build it again (needs Blender 5.2, an NVIDIA GPU, and Python with numpy, scipy, scikit-image and opencv-python):

```bash
BLENDER=/path/to/blender blender/make.sh
```

## Build a home

Needs Linux, an NVIDIA GPU with 24 GB, Python 3.10 and PyTorch 2.5.1 (CUDA 12.4) in a conda environment called `house-tour`.

```bash
# 1. Trainer, with two small changes
git clone https://github.com/samuelm2/gsplat && git -C gsplat checkout 2b9c536 && git -C gsplat apply ../patches/gsplat.patch

# 2. Photos: the undistorted NYC scene from https://smerf-3d.github.io/ goes in data/nyc (images/, images_2/, sparse/0/)
#    Its images_2 files are PNGs with a .JPG name, so give them the right name in images_2_png/
mkdir -p data/nyc/images_2_png && for f in data/nyc/images_2/*; do ln -s ../images_2/$(basename $f) data/nyc/images_2_png/$(basename ${f%.*}).png; done
echo 5.6 > data/nyc/world_scale.txt

# 3. Train (GPU 0, 60k steps, 4 million splats), then build the walkthrough
./train.sh data/nyc runs/final 0 60000 4000000 --test_every 100000 --global_scale 0.3 --opacity_reg 0.001
python make_tour.py --data data/nyc --run runs/final --home homes/nyc.json --name nyc
```

| File | What it does |
|---|---|
| `train.sh` | Trains a splat from a COLMAP folder on one GPU |
| `make_tour.py` | Levels the floor, sets real-world scale, finds walls, draws the floor plan, plans the guided route |
| `homes/*.json` | Title, credit and room list for each home. `photo` is the photo number whose view opens the room |

## Notes on training

- The trainer scales every scene to about the size of one room. In a whole home, 1 unit then becomes about 5.6 m, the splats
  grow very large and training fails. `world_scale.txt` undoes this, so 1 unit is about 1 m.
- Zip-NeRF has the same problem. Its default near limit of 0.2 meant about 1.9 m here, so it ignored most of each room
  and scored 15.2. With 0.01 (about 9 cm) it scored 27.5.
- A low opacity penalty helps. `--opacity_reg 0.002` instead of 0.01 raised the PSNR from 26.1 to 27.2 and keeps blank walls and
  dark corners solid.
- More photos lengthen the camera step but not the training. Finding the cameras with GLOMAP took 0.9 min for 250 photos, 3.3 for 500,
  7.6 for 750 and 12.1 for 990 (`model-comparison/timing-by-frames.csv`).

## Credits

- Photos and scene: [Zip-NeRF dataset](https://smerf-3d.github.io/), Google Research, CC BY 4.0
- Viewer: [Spark](https://github.com/sparkjsdev/spark) and [three.js](https://github.com/mrdoob/three.js), both MIT
- Wood, fabric and leather scans in the Blender version: [Poly Haven](https://polyhaven.com/), CC0
- Trainer: [gsplat](https://github.com/samuelm2/gsplat). Other methods are linked in `model-comparison/README.md`
- The Depth Anything 3 Giant and Pi3X weights are for non-commercial use

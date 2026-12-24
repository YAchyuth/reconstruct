"""Same photos, cameras and hidden set, in the format NeRFStudio reads."""
from common import *
rn, c2w, K, (W, H) = reference()
o = ROOT / "runs/data-nerf"; o.mkdir(parents=True, exist_ok=True)
fr = []
for n, m in zip(rn, c2w):
    g = m.copy(); g[:3, 1:3] *= -1                               # OpenCV -> OpenGL axes
    fr.append({"file_path": image_path(n), "transform_matrix": g.tolist()})
t = [f["file_path"] for i, f in enumerate(fr) if i % 8 == 0]
(o / "transforms.json").write_text(json.dumps({"camera_model": "PINHOLE", "w": W, "h": H, "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
    "k1": 0, "k2": 0, "p1": 0, "p2": 0, "frames": fr, "train_filenames": [f["file_path"] for i, f in enumerate(fr) if i % 8], "val_filenames": t, "test_filenames": t}))
print("OK", len(fr), len(t))

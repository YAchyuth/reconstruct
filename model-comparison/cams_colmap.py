"""Score a COLMAP/GLOMAP result and turn it into a training folder.  cams_colmap.py NAME SPARSE_DIR MINUTES"""
import sys
import pycolmap
from common import *
name, sparse, minutes = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
best = max((pycolmap.Reconstruction(str(d)) for d in sparse.iterdir() if (d / "images.bin").exists()), key=lambda r: len(r.images))
ims = sorted((im for im in best.images.values()), key=lambda im: im.name)
c2w = []
for im in ims:
    m = im.cam_from_world
    m = (m() if callable(m) else m).matrix()
    w = np.eye(4); w[:3] = m
    c2w.append(np.linalg.inv(w))
c2w = np.stack(c2w)
got = [im.name for im in ims]
cam = list(best.cameras.values())[0]
Kf = cam.calibration_matrix()
P = np.stack([p.xyz for p in best.points3D.values()]); C = np.stack([p.color for p in best.points3D.values()])
np.savez(ROOT / f"cams/{name}.npz", names=np.array(got), c2w=c2w, K=Kf)
write_colmap(ROOT / f"runs/data-{name}", got, c2w, Kf, (cam.width, cam.height), P, C)
record("cameras", name, minutes=minutes, pieces=len(list(sparse.iterdir())), focal_error_pct=round(100 * (Kf[0, 0] / 1209.08 - 1), 2), **score_cameras(got, c2w))
print("OK", name)

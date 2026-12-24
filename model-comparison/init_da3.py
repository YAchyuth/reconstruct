"""Starting points for 3DGS from Depth Anything 3, using the known cameras. Fills blank walls that COLMAP leaves empty."""
import torch
from PIL import Image
from depth_anything_3.api import DepthAnything3
from common import *
rn, c2w, K, (W, H) = reference()
from datasets.colmap import Parser
ps = Parser(str(DATA), factor=2, normalize=True, test_every=8)
# Its own scale step fails when photos were taken along a straight line. Each photo is scaled against known points below, so skip it.
DepthAnything3._align_to_input_extrinsics_intrinsics = lambda self, e, i, p, *a, **k: p
net = DepthAnything3.from_pretrained(str(ROOT / "weights/DA3-GIANT-1.1")).to("cuda").eval()
rng = np.random.default_rng(0)
P, C, ratios = [ps.points], [ps.points_rgb], []
train = [i for i in range(len(rn)) if i % 8]
for s in range(0, len(train), 24):
    idx = train[s:s + 24]
    w2c = np.linalg.inv(c2w[idx]).astype(np.float32)
    o = net.inference([image_path(rn[i]) for i in idx], extrinsics=w2c, intrinsics=np.tile(K, (len(idx), 1, 1)).astype(np.float32), process_res=518)
    for j, i in enumerate(idx):
        d = np.asarray(o.depth[j]); h, w = d.shape
        x = ps.points[ps.point_indices[rn[i]]] @ w2c[j][:3, :3].T + w2c[j][:3, 3]
        u = (x[:, 0] / x[:, 2] * K[0, 0] + K[0, 2]) * w / W; v = (x[:, 1] / x[:, 2] * K[1, 1] + K[1, 2]) * h / H
        g = (x[:, 2] > .1) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
        if g.sum() < 50: continue
        r = x[g, 2] / np.maximum(d[v[g].astype(int), u[g].astype(int)], 1e-6)
        s_ = np.median(r); ratios.append(s_)
        if np.median(abs(r / s_ - 1)) > .08: continue            # depth disagrees with the known points: skip this photo
        im = np.asarray(Image.open(image_path(rn[i])).convert("RGB").resize((w, h)))
        gy, gx = np.gradient(np.log(np.maximum(d, 1e-6)))
        ok = np.nonzero((abs(gx) + abs(gy) < .04).ravel() & (d.ravel() * s_ < 8))[0]
        k = rng.choice(ok, min(3000, len(ok)), False); yy, xx = np.divmod(k, w); z = d.ravel()[k] * s_
        q = np.stack([((xx + .5) * W / w - K[0, 2]) / K[0, 0] * z, ((yy + .5) * H / h - K[1, 2]) / K[1, 1] * z, z], 1)
        P.append(q @ c2w[i][:3, :3].T + c2w[i][:3, 3]); C.append(im[yy, xx])
P, C = np.concatenate(P), np.concatenate(C)
_, keep = np.unique(np.floor(P / .03).astype(np.int64), axis=0, return_index=True)
print("scale ratio", np.percentile(ratios, [5, 50, 95]).round(3), "photos used", len(P) and len(ratios), "points", len(P), "->", len(keep))
Kf = K.copy(); Kf[0] *= 2787 / W; Kf[1] *= 1586 / H
write_colmap(ROOT / "runs/data-da3init", rn, c2w, Kf, (2787, 1586), P[keep], C[keep])
print("OK")

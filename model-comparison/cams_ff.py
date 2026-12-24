"""Camera positions from a feed-forward model: vggt | da3 | pi3x | mapanything

None of these can take 990 photos at once on a 24 GB card. So every model gets the same treatment: overlapping groups
of photos (neighbours, plus groups spread over the whole home), then all groups are fitted together."""
import sys, time
import numpy as np, torch
from PIL import Image
from common import *

model_name = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 64
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0          # for a quick check
NM = names()[:LIMIT] if LIMIT else names()
N, dev = len(NM), "cuda"
W, H = 518, 294                                                # multiples of 14, same shape as the photos
GX, GY = np.meshgrid(np.arange(10, W, 21), np.arange(10, H, 21))   # sparse grid of pixels kept as 3D points
GX, GY = GX.ravel(), GY.ravel()


def load(idx):
    return torch.stack([torch.from_numpy(np.asarray(Image.open(image_path(NM[i])).convert("RGB").resize((W, H), Image.LANCZOS))
                                         .copy()).permute(2, 0, 1) / 255 for i in idx]).to(dev)


# Every runner returns c2w [n,4,4], K [n,3,3] in pixels of a W x H picture, depth [n,H,W]
if model_name == "vggt":
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    net = VGGT()
    net.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/model.pt", map_location="cpu"))
    net = net.to(dev).eval()

    def run(idx):
        im = load(idx)[None]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            tok, ps = net.aggregator(im)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            tok = [t.float() if t is not None else None for t in tok]
            e, k = pose_encoding_to_extri_intri(net.camera_head(tok)[-1], im.shape[-2:])
            d, _ = net.depth_head(tok, im, ps, frames_chunk_size=8)
        w = torch.eye(4).repeat(len(idx), 1, 1)
        w[:, :3] = e[0].float().cpu()
        return torch.linalg.inv(w).numpy(), k[0].float().cpu().numpy(), d[0, ..., 0].float().cpu().numpy()
elif model_name == "da3":
    from depth_anything_3.api import DepthAnything3
    net = DepthAnything3.from_pretrained(str(ROOT / "weights/DA3-GIANT-1.1")).to(dev).eval()

    def run(idx):
        p = net.inference([image_path(NM[i]) for i in idx], process_res=518)
        h, w = p.depth.shape[1:]
        e = np.asarray(p.extrinsics, np.float64)
        m = np.tile(np.eye(4), (len(idx), 1, 1))
        m[:, :3] = e[:, :3]
        K = np.asarray(p.intrinsics, np.float64).copy()
        K[:, 0] *= W / w
        K[:, 1] *= H / h
        d = torch.nn.functional.interpolate(torch.from_numpy(np.asarray(p.depth))[:, None].float(), (H, W), mode="nearest")[:, 0]
        return np.linalg.inv(m), K, d.numpy()
elif model_name == "pi3x":
    sys.path.insert(0, str(ROOT / "repos/Pi3"))
    from pi3.models.pi3x import Pi3X
    net = Pi3X.from_pretrained(str(ROOT / "weights/Pi3X")).to(dev).eval()

    def run(idx):
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            o = net(load(idx)[None])
        lp = o["local_points"][0].float().cpu().numpy()
        z = lp[..., 2]
        ys, xs = np.mgrid[0:H, 0:W]
        K = np.zeros((len(idx), 3, 3))
        for j in range(len(idx)):                              # focal length that explains the points best
            u, v, X, Y = xs.ravel() + .5 - W / 2, ys.ravel() + .5 - H / 2, (lp[j, ..., 0] / z[j]).ravel(), (lp[j, ..., 1] / z[j]).ravel()
            g = np.isfinite(X) & np.isfinite(Y) & (z[j].ravel() > 1e-3)
            K[j] = [[np.median(u[g][abs(X[g]) > .1] / X[g][abs(X[g]) > .1]), 0, W / 2], [0, np.median(v[g][abs(Y[g]) > .1] / Y[g][abs(Y[g]) > .1]), H / 2], [0, 0, 1]]
        return o["camera_poses"][0].float().cpu().numpy().astype(np.float64), K, z
elif model_name == "mapanything":
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images
    net = MapAnything.from_pretrained(str(ROOT / "weights/map-anything")).to(dev).eval()

    def run(idx):
        v = load_images([image_path(NM[i]) for i in idx])
        p = net.infer(v, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=False, mask_edges=False)
        c = np.stack([q["camera_poses"][0].float().cpu().numpy() for q in p]).astype(np.float64)
        K = np.stack([q["intrinsics"][0].float().cpu().numpy() for q in p]).astype(np.float64)
        z = torch.stack([q["depth_z"][0, ..., 0].float().cpu() for q in p])
        h, w = z.shape[1:]
        K[:, 0] *= W / w
        K[:, 1] *= H / h
        return c, K, torch.nn.functional.interpolate(z[:, None], (H, W), mode="nearest")[:, 0].numpy()
else:
    sys.exit("unknown model")

t0 = time.time()
step = SIZE // 2
groups = [list(range(s, min(s + SIZE, N))) for s in range(0, max(N - step, 1), step)]
n_local = len(groups)
if N > 4 * SIZE:
    groups += [sorted(set(np.linspace(o, N - 1, SIZE).astype(int))) for o in (0, 3, 6, 9)]     # whole-home groups
cw, Ks, pts = [], [[] for _ in range(N)], {}
for g, idx in enumerate(groups):
    c, K, d = run(idx)
    cw.append(c)
    for j, i in enumerate(idx):
        Ks[i].append(K[j])
        if i not in pts or g < n_local:
            pts[i] = (g, d[j][GY, GX].astype(np.float32))
    print(f"group {g + 1}/{len(groups)} {time.time() - t0:.0f}s  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
seconds = time.time() - t0

np.savez_compressed(ROOT / f"cams/raw-{model_name}{'-test' if LIMIT else ''}.npz", names=np.array(NM), seconds=seconds, n_local=n_local,
    size=SIZE, groups=np.array([np.pad(g, (0, SIZE - len(g)), constant_values=-1) for g in groups]),
    cw=np.stack([np.concatenate([c, np.tile(np.eye(4), (SIZE - len(c), 1, 1))]) for c in cw]),
    K=np.stack([np.median(np.stack(k), 0) for k in Ks]), pg=np.array([pts[i][0] for i in range(N)]), z=np.stack([pts[i][1] for i in range(N)]))
del net; torch.cuda.empty_cache()
if not LIMIT:
    import fuse
    fuse.main(model_name)

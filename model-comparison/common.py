"""Shared pieces: reference cameras, alignment, scoring, COLMAP writing."""
import json, os, struct, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data/nyc"
sys.path.insert(0, str(ROOT.parent / "gsplat/examples"))


def names():
    return sorted(p.name for p in (DATA / "images").iterdir())


def image_path(n, half=True):
    return str(DATA / "images_2_png" / (n[:-4] + ".png")) if half else str(DATA / "images" / n)


def reference():
    """(names, c2w [N,4,4] in metres, K at half size, (w,h))"""
    from datasets.colmap import Parser
    p = Parser(str(DATA), factor=2, normalize=True, test_every=8)
    return p.image_names, p.camtoworlds, list(p.Ks_dict.values())[0], list(p.imsize_dict.values())[0]


def umeyama(a, b, w=None):
    """Similarity (s,R,t) with b ~ s R a + t."""
    w = np.ones(len(a)) if w is None else w
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    A, B = a - ma, b - mb
    U, D, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / max((w[:, None] * A * A).sum(), 1e-12)
    return s, R, mb - s * R @ ma


def apply(T, c2w):
    s, R, t = T
    o = c2w.copy()
    o[:, :3, :3] = R @ c2w[:, :3, :3]
    o[:, :3, 3] = s * c2w[:, :3, 3] @ R.T + t
    return o


def rot_deg(A, B):
    c = (np.einsum("nij,nij->n", A, B) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def robust_align(est, ref, iters=400, thresh=0.5):
    """RANSAC + reweighting, so a few lost photos don't ruin the fit."""
    a, b = est[:, :3, 3], ref[:, :3, 3]
    rng, best = np.random.default_rng(0), (-1, None)
    for _ in range(iters):
        i = rng.choice(len(a), 4, False)
        T = umeyama(a[i], b[i])
        if not np.isfinite(T[0]) or T[0] <= 0:
            continue
        e = np.linalg.norm(T[0] * a @ T[1].T + T[2] - b, axis=1)
        if (e < thresh).sum() > best[0]:
            best = ((e < thresh).sum(), T)
    T = best[1]
    for _ in range(20):
        e = np.linalg.norm(T[0] * a @ T[1].T + T[2] - b, axis=1)
        T = umeyama(a, b, 1 / (1 + (e / 0.1) ** 2))
    return T


def score_cameras(got, c2w):
    """got: list of names; c2w: their estimated poses. Compares with the reference, in cm and degrees."""
    rn, ref, _, _ = reference()
    ix = {n: i for i, n in enumerate(rn)}
    r = ref[[ix[n] for n in got]]
    al = apply(robust_align(c2w, r), c2w)
    e = np.linalg.norm(al[:, :3, 3] - r[:, :3, 3], axis=1) * 100
    d = rot_deg(al[:, :3, :3], r[:, :3, :3])
    n = len(rn)
    return {"photos_placed": len(got), "photos_total": n, "median_cm": round(float(np.median(e)), 2),
            "p90_cm": round(float(np.percentile(e, 90)), 1), "median_deg": round(float(np.median(d)), 3),
            "within_5cm_2deg": round(float(((e < 5) & (d < 2)).sum() / n), 4),
            "within_25cm_5deg": round(float(((e < 25) & (d < 5)).sum() / n), 4)}


def quat(R):
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return q if q[0] >= 0 else -q


def write_colmap(folder, got, c2w, K_full, size_full, pts, rgb):
    """COLMAP folder with the photos linked in, one shared pinhole camera and starting points.

    Each point gets one real observation, because the trainer's reader expects tracks."""
    folder = Path(folder)
    sp = folder / "sparse/0"
    sp.mkdir(parents=True, exist_ok=True)
    for d in ("images", "images_2_png", "images_2"):
        (folder / d).mkdir(exist_ok=True)
    keep = set(got)
    for n in keep:
        for d, m in (("images", n), ("images_2_png", n[:-4] + ".png"), ("images_2", n)):
            q = folder / d / m
            if not q.exists():
                q.symlink_to((DATA / d / m).resolve())
    (folder / "world_scale.txt").write_text((DATA / "world_scale.txt").read_text())
    with open(sp / "cameras.bin", "wb") as f:
        f.write(struct.pack("<QiiQQ4d", 1, 1, 1, *size_full, K_full[0, 0], K_full[1, 1], K_full[0, 2], K_full[1, 2]))
    owner = np.arange(len(pts)) % len(got)
    slot = np.arange(len(pts)) // len(got)
    with open(sp / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(got)))
        for i, (n, m) in enumerate(zip(got, c2w)):
            w = np.linalg.inv(m)
            f.write(struct.pack("<i7di", i + 1, *quat(w[:3, :3]), *w[:3, 3], 1) + n.encode() + b"\0")
            mine = np.nonzero(owner == i)[0]
            f.write(struct.pack("<Q", len(mine)))
            f.write(b"".join(struct.pack("<ddq", 1.0, 1.0, int(j) + 1) for j in mine))
    with open(sp / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for j, (p, c) in enumerate(zip(pts, rgb)):
            f.write(struct.pack("<Q3d3BdQii", j + 1, *p, *[int(v) for v in c], 1.0, 1, int(owner[j]) + 1, int(slot[j])))


def record(kind, name, **kw):
    """Append to results.json (safe when two GPUs finish together)."""
    import fcntl
    f = ROOT / "results.json"
    with open(ROOT / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        r = json.loads(f.read_text()) if f.exists() else {}
        r.setdefault(kind, {}).setdefault(name, {}).update(kw, updated=time.strftime("%Y-%m-%d %H:%M"))
        f.write_text(json.dumps(r, indent=1))

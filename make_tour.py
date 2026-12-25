#!/usr/bin/env python3
"""Turn a trained home into a walkable web tour.

  make_tour.py --data data/nyc --run runs/nyc-full --home homes/nyc.json --name nyc

Writes docs/scenes/NAME/: scene.spz, scene.json (scale, walls, rooms, guided route), plan.webp
"""
import argparse, base64, json, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy import ndimage as nd
from skimage.graph import route_through_array

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "gsplat/examples"))
Y = np.array([0, 1.0, 0])
CELL = 0.05            # meters per cell of the walking map
BODY = 0.20            # keep this far from walls and furniture


def rotation(a, b):
    v, c = np.cross(a, b), a @ b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def fit_floor(points, cams, up):
    """Refine `up` with the biggest near-horizontal plane below the cameras. Returns (up, floor height)."""
    rng = np.random.default_rng(0)
    for _ in range(2):
        r = rotation(up, Y)
        x, h = points @ r.T, (cams @ r.T)[:, 1]
        tol = 0.02 * (np.median(h) - np.percentile(x[:, 1], 2))
        z = x[x[:, 1] < np.percentile(h, 5) - 5 * tol]
        i = rng.integers(0, len(z), (4000, 3))
        a = z[i[:, 0]]
        n = np.cross(z[i[:, 1]] - a, z[i[:, 2]] - a)
        size = np.linalg.norm(n, axis=1)
        ok = size > 1e-7
        a, n = a[ok], n[ok] / size[ok, None]
        ok = abs(n[:, 1]) > 0.93
        a, n = a[ok], n[ok]
        s = z[rng.choice(len(z), min(5000, len(z)), False)]
        j = int(np.argmax([(abs((s - p) @ q) < tol).sum() for p, q in zip(a, n)]))
        p, q = a[j], n[j]
        for _ in range(5):
            inside = z[abs((z - p) @ q) < tol]
            p = inside.mean(0)
            q = np.linalg.svd(inside - p, full_matrices=False)[2][2]
        q = q * np.sign(q[1])
        up = q @ r
        up /= np.linalg.norm(up)
    return up, float(p @ q)


def yaw_pitch(f):
    f = f / np.linalg.norm(f)
    return float(np.arctan2(-f[0], -f[2])), float(np.arcsin(np.clip(f[1], -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--camera-height", type=float, default=1.5, help="how high the camera was held, in meters; sets the scale")
    ap.add_argument("--prune", type=int, default=8, help="drop splats fainter than this (0-255)")
    a = ap.parse_args()
    home, run = json.loads(Path(a.home).read_text()), Path(a.run)
    out = ROOT / "docs/scenes" / a.name
    out.mkdir(parents=True, exist_ok=True)

    from datasets.colmap import Parser
    ps = Parser(a.data, factor=2, normalize=True, test_every=8)
    c2w, points = ps.camtoworlds, ps.points
    up = -c2w[:, :3, 1].mean(0)
    up, floor = fit_floor(points, c2w[:, :3, 3], up / np.linalg.norm(up))
    r = rotation(up, Y)
    cams, look = c2w[:, :3, 3] @ r.T, c2w[:, :3, 2] @ r.T
    scale = a.camera_height / float(np.median(cams[:, 1]) - floor)
    m = np.eye(4)                                   # trained units -> meters, floor at 0, y up
    m[:3, :3] = r * scale
    m[1, 3] = -floor * scale
    cams = cams * scale + m[:3, 3]
    print(f"Scale: 1 unit = {scale:.2f} m. Cameras cover {np.ptp(cams[:, 0]):.1f} x {np.ptp(cams[:, 2]):.1f} m")

    # --- export ---
    tool = ROOT / "tools/spz_convert"
    pruned = run / "ply/pruned.ply"
    subprocess.run([tool, run / "ply/splat.ply", pruned, "-a", str(a.prune)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([tool, pruned, out / "scene.spz"], check=True, stdout=subprocess.DEVNULL)
    v = PlyData.read(str(pruned))["vertex"]
    col = lambda *names: np.stack([np.asarray(v[n], np.float32) for n in names], 1)
    xyz = col("x", "y", "z") @ m[:3, :3].T + m[:3, 3]
    alpha = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float32)))
    size = np.exp(col("scale_0", "scale_1", "scale_2")) * scale
    q = col("rot_0", "rot_1", "rot_2", "rot_3")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rgb = np.clip(col("f_dc_0", "f_dc_1", "f_dc_2") * 0.28209 + 0.5, 0, 1)
    print(f"Splats: {len(xyz):,} after pruning, {(out / 'scene.spz').stat().st_size / 1e6:.1f} MB")

    # --- sample points across each solid splat, so large flat wall splats leave no holes ---
    solid = (alpha > 0.35) & (size.max(1) < 2.0) & (xyz[:, 1] > -0.25) & (xyz[:, 1] < 2.1)
    p, s, qq, c, w = xyz[solid], size[solid], q[solid], rgb[solid], alpha[solid]
    big2 = np.sort(s, 1)
    area = big2[:, 1] * big2[:, 2] * 9
    k = np.clip((area / 0.02 ** 2).astype(int), 1, 3000)
    i = np.repeat(np.arange(len(p)), k)
    rng = np.random.default_rng(0)
    d = np.clip(rng.normal(size=(len(i), 3)), -1.6, 1.6).astype(np.float32) * s[i]
    qw, qv = qq[i, :1], qq[i, 1:]
    t = 2 * np.cross(qv, d)
    d = d + qw * t + np.cross(qv, t)
    pts = p[i] + d @ r.T
    weight = (w * np.minimum(area / k, 0.005) / 0.005)[i]      # share of one 5 x 10 cm wall patch this sample covers

    lo = np.minimum(np.percentile(points @ m[:3, :3].T + m[:3, 3], 0.5, 0), cams.min(0))[[0, 2]] - 0.6
    hi = np.maximum(np.percentile(points @ m[:3, :3].T + m[:3, 3], 99.5, 0), cams.max(0))[[0, 2]] + 0.6
    nx, nz = np.ceil((hi - lo) / CELL).astype(int)

    # --- walking map: blocked where something solid stands between knee and head height ---
    band = (pts[:, 1] > 0.3) & (pts[:, 1] < 1.7)
    g = np.column_stack([((pts[band][:, [0, 2]] - lo) / CELL).astype(int), ((pts[band][:, 1] - 0.3) / 0.1).astype(int)])
    ok = (g >= 0).all(1) & (g[:, 0] < nx) & (g[:, 1] < nz) & (g[:, 2] < 14)
    vox = np.zeros((nz, nx, 14), np.float32)
    np.add.at(vox, (g[ok][:, 1], g[ok][:, 0], g[ok][:, 2]), weight[band][ok])
    layers = (vox > 0.5).sum(2)
    blocked = nd.binary_opening(layers >= 2, np.ones((2, 2))) | (layers >= 5)

    cc = ((cams[:, [0, 2]] - lo) / CELL).astype(int)
    trail = np.zeros((nz, nx), bool)                # the photographer really stood and walked here
    for j in range(len(cams)):
        a0, b0 = cc[j], cc[min(j + 1, len(cams) - 1)]
        if np.linalg.norm(a0 - b0) * CELL > 0.7:
            b0 = a0
        n = int(np.abs(a0 - b0).max()) + 1
        line = np.round(np.linspace(a0, b0, n)).astype(int)
        trail[line[:, 1], line[:, 0]] = True
    trail = nd.distance_transform_edt(~trail) * CELL < 0.12
    blocked &= ~trail
    clear = nd.distance_transform_edt(~blocked) * CELL
    # Spread out from the trail by up to 1 m, but only through open space, so it can't leak through walls.
    free = nd.binary_dilation(trail, np.ones((3, 3)), iterations=int(1.0 / CELL), mask=(clear > BODY) | trail)
    lab, _ = nd.label(free)
    keep = np.bincount(lab[cc[:, 1], cc[:, 0]])
    keep[0] = 0
    free = lab == keep.argmax()
    print(f"Walkable: {free.sum() * CELL ** 2:.0f} m2; {keep.max() / len(cams):.0%} of the cameras are in the connected area")

    fz, fx = np.nonzero(free)
    near_i = nd.distance_transform_edt(~free, return_indices=True)[1]
    to_cell = lambda x, z: (int(np.clip((z - lo[1]) / CELL, 0, nz - 1)), int(np.clip((x - lo[0]) / CELL, 0, nx - 1)))
    to_xz = lambda rz, rx: (lo[0] + (rx + 0.5) * CELL, lo[1] + (rz + 0.5) * CELL)

    stops = []
    for st in home["stops"]:
        n = st["photo"]
        yaw, pitch = yaw_pitch(look[n])
        cell = to_cell(cams[n, 0], cams[n, 2])
        cell = tuple(int(near_i[k][cell]) for k in (0, 1))
        x, z = to_xz(*cell)
        stops.append({"label": st["label"], "x": round(x, 3), "z": round(z, 3), "yaw": round(st.get("yaw", yaw), 3),
                      "pitch": round(float(np.clip(st.get("pitch", pitch), -0.3, 0.15)), 3), "_c": cell})

    # --- guided route: shortest comfortable path between the rooms, looking where it walks ---
    cost = np.where(free, 1 + 3 * np.exp(-clear / 0.25), 1e6)
    route, step = [], 0.2                           # one key every 0.2 s
    turn = lambda a, b: np.arctan2(np.sin(b - a), np.cos(b - a))
    yaw, pitch = stops[0]["yaw"], stops[0]["pitch"]

    def pan(x, z, to_yaw, to_pitch, hold=1.4):
        nonlocal yaw, pitch
        dy, n = turn(yaw, to_yaw), 0
        n = max(2, int(abs(dy) / 0.9 / step))
        for e in np.linspace(0, 1, n):
            e = e * e * (3 - 2 * e)
            route.append([x, z, yaw + dy * e, pitch + (to_pitch - pitch) * e])
        yaw, pitch = yaw + dy, to_pitch
        route.extend([[x, z, yaw, pitch]] * int(hold / step))

    for a1, b1 in zip(stops, stops[1:]):
        cells, _ = route_through_array(cost, a1["_c"], b1["_c"], fully_connected=True, geometric=True)
        xy = np.array([to_xz(*q_) for q_ in cells])
        if len(xy) > 8:
            xy = np.column_stack([nd.gaussian_filter1d(xy[:, k], 4, mode="nearest") for k in (0, 1)])
        xy[0], xy[-1] = (a1["x"], a1["z"]), (b1["x"], b1["z"])
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if dist[-1] < 0.3:
            pan(b1["x"], b1["z"], b1["yaw"], b1["pitch"])
            continue
        at = np.arange(0, dist[-1], 0.9 * step)
        walk = np.column_stack([np.interp(at, dist, xy[:, k]) for k in (0, 1)])
        ahead = np.column_stack([np.interp(np.minimum(at + 0.7, dist[-1]), dist, xy[:, k]) for k in (0, 1)]) - walk
        yaws = np.unwrap(np.arctan2(-ahead[:, 0], -ahead[:, 1]))
        good = np.linalg.norm(ahead, axis=1) > 0.25
        if good.any():
            yaws = np.interp(np.arange(len(yaws)), np.nonzero(good)[0], yaws[good])
        yaws = nd.gaussian_filter1d(yaws, 3, mode="nearest")
        pan(*walk[0], float(yaws[0]), -0.05, hold=0)
        for (x, z), yy in zip(walk, yaws):
            yaw = yaw + turn(yaw, yy)
            route.append([x, z, yaw, -0.05])
        pitch = -0.05
        pan(b1["x"], b1["z"], b1["yaw"], b1["pitch"])
    for s_ in stops:
        del s_["_c"]

    # --- floor plan seen from above ---
    px = 0.02
    order = np.argsort(pts[:, 1])
    pw, ph = ((hi - lo) / px).astype(int)
    u = ((pts[order][:, [0, 2]] - lo) / px).astype(int)
    ok = (u >= 0).all(1) & (u[:, 0] < pw) & (u[:, 1] < ph)
    plan = np.zeros((ph, pw, 4), np.uint8)
    u, cc_ = u[ok], (c[i][order][ok] * 255).astype(np.uint8)
    plan[u[:, 1], u[:, 0], :3] = cc_
    plan[u[:, 1], u[:, 0], 3] = 255
    img = np.stack([nd.median_filter(plan[..., j], 3) for j in range(4)], 2)
    # Keep only the home: the walkable rooms plus the furniture and walls right around them.
    at_x = np.clip(((np.arange(pw) + 0.5) * px / CELL).astype(int), 0, nx - 1)
    at_z = np.clip(((np.arange(ph) + 0.5) * px / CELL).astype(int), 0, nz - 1)
    inside = nd.binary_closing(np.pad(free, 30), np.ones((3, 3)), iterations=14)[30:-30, 30:-30] | free
    near = nd.gaussian_filter((nd.distance_transform_edt(~inside) * CELL < 0.35).astype(np.float32), 1)[np.ix_(at_z, at_x)] > 0.5
    bare = near & (img[..., 3] == 0)                # floor too plain to be captured as solid splats
    rgbf = img[..., :3].astype(np.float32)
    rgbf = 255 * (rgbf / 255) ** 0.75               # lift dark rooms so the small map stays readable
    rgbf[bare] = (122, 98, 74)
    img = np.dstack([rgbf.clip(0, 255).astype(np.uint8), np.where(near, 255, 0).astype(np.uint8)])
    Image.fromarray(img).save(out / "plan.webp", quality=84)

    scene = {"title": home["title"], "credit": home.get("credit"), "credit_url": home.get("credit_url"), "file": "scene.spz",
             "matrix": [round(float(x), 6) for x in m.T.ravel()], "eye": a.camera_height, "stops": stops,
             "walk": {"x": round(float(lo[0]), 3), "z": round(float(lo[1]), 3), "cell": CELL, "w": int(nx), "h": int(nz),
                      "bits": base64.b64encode(np.packbits(free.ravel(), bitorder="little")).decode()},
             "plan": {"file": "plan.webp", "w": round(pw * px, 3), "h": round(ph * px, 3)},
             "step": step, "route": np.round(np.array(route), 3).tolist()}
    (out / "scene.json").write_text(json.dumps(scene, ensure_ascii=False))
    index = ROOT / "docs/scenes/scenes.json"
    items = json.loads(index.read_text()) if index.exists() else []
    if a.name not in [s_["name"] for s_ in items]:
        items.append({"name": a.name, "title": home["title"]})
        index.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n")
    print(f"Guided route: {len(route) * step:.0f} s. Written to {out}")


if __name__ == "__main__":
    main()

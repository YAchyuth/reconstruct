"""Room stops and the guided route for the web page.  python route.py OUT WEB"""
import base64, json, os, sys
import numpy as np
from scipy import ndimage as nd
from skimage.graph import route_through_array
HERE = os.path.dirname(os.path.abspath(__file__)); OUT, WEB = sys.argv[1:3]
free = np.load(OUT + "/free.npy"); W = json.load(open(WEB + "/walk.json")); z = np.load(HERE + "/cameras.npz"); C = z["c2w"]
STOPS = [("Hall", 310), ("Living room", 240), ("Study", 15), ("Main bedroom", 550), ("Piano room", 890), ("Kitchen", 620), ("Dining area", 680)]
BOX = dict(living=(3.73, 8.88, -4.05, 1.365), kitchen=(-8.30, -3.70, -3.88, 1.55), bedroom=(3.80, 8.90, 3.13, 7.39), hall=(-.11, 3.12, -.165, 4.30), study=(-.14, 3.51, -3.92, -.286), piano=(-3.62, -.37, -3.92, -.22), entry=(-1.51, -.42, 1.70, 3.02))
AT = dict(living=(6.0, -1.0), kitchen=(-6.2, -1.7), bedroom=(6.0, 4.6), hall=(1.7, 1.6), study=(1.6, -1.9), piano=(-1.75, -1.9), entry=(-.95, 2.2))
cell, lo = W["cell"], (W["x"], W["y"]); clear = nd.distance_transform_edt(free) * cell; near = nd.distance_transform_edt(~free, return_indices=True)[1]
to_cell = lambda x, y: tuple(int(np.clip((v - l) / cell, 0, n - 1)) for v, l, n in ((y, lo[1], W["h"]), (x, lo[0], W["w"]))); to_xz = lambda r, c: (lo[0] + (c + .5) * cell, -(lo[1] + (r + .5) * cell))
stops = []
for label, i in STOPS:
    p, f = C[i][:3, 3], C[i][:3, 2]; c = to_cell(p[0], p[1]); c = tuple(int(near[k][c]) for k in (0, 1)); x, zz = to_xz(*c)
    stops.append({"label": label, "x": round(x, 3), "z": round(zz, 3), "yaw": round(float(np.arctan2(-f[0], f[1])), 3), "pitch": round(float(np.clip(np.arcsin(f[2]), -.25, .1)), 3), "_c": c}); print(label, p.round(2), stops[-1])
cost = np.where(free, 1 + 3 * np.exp(-clear / .25), 1e6); route, step = [], .2; turn = lambda a, b: np.arctan2(np.sin(b - a), np.cos(b - a)); yaw, pitch = stops[0]["yaw"], stops[0]["pitch"]


def pan(x, zz, ty, tp, hold=1.6):
    global yaw, pitch
    dy = turn(yaw, ty); n = max(2, int(abs(dy) / .9 / step))
    for e in np.linspace(0, 1, n): e = e * e * (3 - 2 * e); route.append([x, zz, yaw + dy * e, pitch + (tp - pitch) * e])
    yaw, pitch = yaw + dy, tp; route.extend([[x, zz, yaw, pitch]] * int(hold / step))


for a, b in zip(stops, stops[1:]):
    cells, _ = route_through_array(cost, a["_c"], b["_c"], fully_connected=True, geometric=True); xy = np.array([to_xz(*q) for q in cells])
    if len(xy) > 8: xy = np.column_stack([nd.gaussian_filter1d(xy[:, k], 4, mode="nearest") for k in (0, 1)])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; at = np.arange(0, d[-1], .9 * step); walk = np.column_stack([np.interp(at, d, xy[:, k]) for k in (0, 1)]); ahead = np.column_stack([np.interp(np.minimum(at + .7, d[-1]), d, xy[:, k]) for k in (0, 1)]) - walk
    yaws = np.unwrap(np.arctan2(-ahead[:, 0], -ahead[:, 1])); good = np.linalg.norm(ahead, axis=1) > .25
    if good.any(): last = np.nonzero(good)[0][-1]; yaws[last:] = yaws[last]
    yaws = nd.gaussian_filter1d(yaws, 3, mode="nearest"); pan(walk[0][0], walk[0][1], float(yaws[0]), -.05, 0)
    off = yaw - yaws[0]
    for (x, zz), y in zip(walk, yaws + off): route.append([x, zz, float(y), -.05])
    yaw, pitch = float(yaws[-1] + off), -.05; pan(b["x"], b["z"], b["yaw"], b["pitch"])
for s in stops: s.pop("_c")
files = [f for f in os.listdir(WEB) if f.endswith((".webp", ".glb"))]
json.dump({"range": 8, "exposure": round(2 ** float(sys.argv[3]) if len(sys.argv) > 3 else 1, 3), "eye": 1.5, "bytes": sum(os.path.getsize(f"{WEB}/{f}") for f in files), "walk": W, "rooms": {k: 1 for k in BOX},
           "probes": {k: {"lo": [b[0], 0, -b[3]], "hi": [b[1], 2.88, -b[2]], "at": [AT[k][0], 1.45, -AT[k][1]]} for k, b in BOX.items()}, "stops": stops, "step": step, "route": [[round(float(v), 3) for v in r] for r in route]}, open(WEB + "/scene.json", "w"))
print("route", len(route) * step, "s")

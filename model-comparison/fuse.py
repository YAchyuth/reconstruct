"""Join the overlapping photo groups of a feed-forward model into one set of cameras.  fuse.py MODEL [--dry]"""
import sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Ro
from PIL import Image
from common import *
W, H = 518, 294
GX, GY = [a.ravel() for a in np.meshgrid(np.arange(10, W, 21), np.arange(10, H, 21))]


def fit(src, dst, w=None):
    """Similarity from shared cameras: rotation from their orientations, scale and shift from positions."""
    w = np.ones(len(src)) if w is None else w
    U, _, Vt = np.linalg.svd(np.einsum("n,nij,nkj->ik", w, dst[:, :3, :3], src[:, :3, :3]))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    w = w / w.sum()
    a, b = src[:, :3, 3], dst[:, :3, 3]
    A, B = (a - w @ a) @ R.T, b - w @ b
    s = float((w[:, None] * A * B).sum() / max((w[:, None] * A * A).sum(), 1e-12))
    return max(s, 1e-6), R, w @ b - max(s, 1e-6) * R @ (w @ a)


def rfit(src, dst):
    w = np.ones(len(src))
    for _ in range(15):
        T = fit(src, dst, w)
        a = apply(T, src)
        e = np.linalg.norm(a[:, :3, 3] - dst[:, :3, 3], axis=1)
        d = rot_deg(a[:, :3, :3], dst[:, :3, :3])
        sc = max(np.median(e), 1e-6)
        w = 1 / (1 + (e / (2 * sc)) ** 2) / (1 + (d / 4) ** 2)
    size = np.median(np.linalg.norm(dst[:, :3, 3] - np.median(dst[:, :3, 3], 0), axis=1)) + 1e-9
    return T, float(np.median(e) / size), float(np.median(d))


def main(model, dry=False):
    r = np.load(ROOT / f"cams/raw-{model}.npz")
    NM, groups = [str(n) for n in r["names"]], [[int(i) for i in g if i >= 0] for g in r["groups"]]
    cw, N, nl = [c[:len(g)] for c, g in zip(r["cw"], groups)], len(r["names"]), int(r["n_local"])
    # Links between groups that share photos, with how well the shared photos agree
    L = {}
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            sh = sorted(set(groups[a]) & set(groups[b]))
            if len(sh) >= 4:
                A, B = cw[a][[groups[a].index(i) for i in sh]], cw[b][[groups[b].index(i) for i in sh]]
                T, e, d = rfit(A, B)
                L[a, b] = (len(sh), e, d, A, B)
    cost = lambda l: (0.02 + l[1] + l[2] / 60) / np.sqrt(l[0])
    # Start: strongest links first (minimum spanning tree), so one bad link can't bend the whole home
    T, todo = {0: (1.0, np.eye(3), np.zeros(3))}, set(range(1, len(groups)))
    while todo:
        c = [(cost(l), a, b) for (a, b), l in L.items() if (a in T) != (b in T)]
        if not c:
            break
        _, a, b = min(c)
        A, B = L[a, b][3], L[a, b][4]
        if a in T:
            T[b] = rfit(B, apply(T[a], A))[0]; todo.discard(b)
        else:
            T[a] = rfit(A, apply(T[b], B))[0]; todo.discard(a)
    ids = sorted(T)
    pos = {g: k for k, g in enumerate(ids)}
    P = [(pos[a], pos[b], l) for (a, b), l in L.items() if a in T and b in T]
    x0 = np.concatenate([np.r_[np.log(T[g][0]), Ro.from_matrix(T[g][1]).as_rotvec(), T[g][2]] for g in ids])
    allc = np.concatenate([apply(T[g], cw[g])[:, :3, 3] for g in ids])
    size = np.median(np.linalg.norm(allc - np.median(allc, 0), axis=1))
    un = lambda x: [(np.exp(q[0]), Ro.from_rotvec(q[1:4]).as_matrix(), q[4:]) for q in x.reshape(-1, 7)]

    trust = [min(1.0, 0.01 / (0.002 + l[1] + l[2] / 200)) for *_, l in P]      # links that disagree inside count less

    def res(x):
        t = un(x)
        o = []
        for (a, b, l), v in zip(P, trust):
            p, q = apply(t[a], l[3]), apply(t[b], l[4])
            o += [v * ((p[:, :3, 3] - q[:, :3, 3]) / size).ravel(), v * 0.3 * (p[:, :3, :3] - q[:, :3, :3]).ravel() / 3]
        return np.concatenate(o + [(x[:7] - x0[:7]) * 10])

    S, k = lil_matrix((sum(l[0] * 12 for *_, l in P) + 7, len(x0)), dtype=int), 0
    for a, b, l in P:
        S[k:k + l[0] * 12, 7 * a:7 * a + 7] = 1
        S[k:k + l[0] * 12, 7 * b:7 * b + 7] = 1
        k += l[0] * 12
    S[k:, :7] = 1
    for fs in (0.05, 0.01):
        x0 = least_squares(res, x0, loss="cauchy", f_scale=fs, jac_sparsity=S, x_scale="jac", max_nfev=80).x
    t = dict(zip(ids, un(x0)))

    def merged(t):
        m = [[] for _ in range(N)]
        for g in t:
            for i, q in zip(groups[g], apply(t[g], cw[g])):
                m[i].append(q)
        G = np.tile(np.eye(4), (N, 1, 1))
        for i, l in enumerate(m):
            l = np.stack(l)
            p = np.median(l[:, :3, 3], 0)
            w = 1 / (0.005 * size + np.linalg.norm(l[:, :3, 3] - p, axis=1)) ** 2
            G[i, :3, 3] = (w[:, None] * l[:, :3, 3]).sum(0) / w.sum()
            U, _, Vt = np.linalg.svd(np.einsum("n,nij->ij", w, l[:, :3, :3]))
            G[i, :3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        return G

    G, G0 = merged(t), merged(T)
    _, ref, _, _ = reference()
    loc, per = [], []
    for g in range(len(groups)):
        q = ref[groups[g]]
        e = np.linalg.norm(apply(rfit(cw[g], q)[0], cw[g])[:, :3, 3] - q[:, :3, 3], axis=1) * 100
        per.append(round(float(np.median(e)), 1))
        if g < nl:
            loc.append(e)
    s = score_cameras(NM, G)
    if dry:
        print("groups joined", len(ids), "of", len(groups), "\nper group cm", per[:nl], "\nwhole-home groups cm", per[nl:])
        print("tree ", score_cameras(NM, G0)); print("final", s)
        return
    K = np.median(r["K"], 0)
    Kf = K.copy(); Kf[0] *= 2787 / W; Kf[1] *= 1586 / H; Kf[0, 2], Kf[1, 2] = 2787 / 2, 1586 / 2
    pts, col = [], []
    for i in range(N):
        g = int(r["pg"][i]); g = g if g in t else ids[0]
        z = r["z"][i]; ok = np.isfinite(z) & (z > 1e-3) & (z < np.nanpercentile(z, 97))
        ray = np.stack([(GX + .5 - K[0, 2]) / K[0, 0], (GY + .5 - K[1, 2]) / K[1, 1], np.ones(len(GX))], 1)
        pts.append((ray * z[:, None] * t[g][0])[ok] @ G[i, :3, :3].T + G[i, :3, 3])
        col.append(np.asarray(Image.open(image_path(NM[i])).convert("RGB").resize((W, H)))[GY[ok], GX[ok]])
    np.savez(ROOT / f"cams/{model}.npz", names=np.array(NM), c2w=G, K=Kf)
    write_colmap(ROOT / f"runs/data-{model}", NM, G, Kf, (2787, 1586), np.concatenate(pts), np.concatenate(col))
    record("cameras", model, minutes=round(float(r["seconds"]) / 60, 1), focal_error_pct=round(100 * (Kf[0, 0] / 1209.08 - 1), 2),
           group_median_cm=round(float(np.median(np.concatenate(loc))), 2), **s)
    (ROOT / f"cams/{model}.ok").touch()
    print("OK", model, s)


if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)

"""Small modelling kit for Blender: beveled boxes, lofts, tubes, cushions and materials with real-world texture sizes."""
import math, os
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.geometry import tessellate_polygon

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "tex/out/")
rng = np.random.default_rng(7)

# name: (texture or None, sRGB color, size in m, roughness, metallic, normal strength, extra)
MATS = {
    "wall": (None, (215, 207, 188), 1, .9, 0, 0, {}), "wall_living": (None, (223, 218, 205), 1, .9, 0, 0, {}), "ceiling": (None, (236, 233, 225), 1, .95, 0, 0, {}),
    "trim": (None, (235, 234, 230), 1, .38, 0, 0, {}), "door": (None, (233, 232, 228), 1, .36, 0, 0, {}),
    "floor": ("floor", None, 3.42, .27, 0, .5, {"coat": .25}), "slate": ("slate", None, 2.4, .42, 0, .7, {}), "granite": ("granite", None, .8, .07, 0, 0, {}),
    "honey": ("honey", None, 1.1, .4, 0, .2, {}), "oak": ("oak", None, 1.5, .42, 0, .25, {}), "oakdark": ("oakdark", None, 1.5, .4, 0, .25, {}), "cherry": ("cherry", None, 1.0, .36, 0, .2, {}), "maple": ("maple", None, 1.0, .4, 0, .2, {}),
    "walnut": ("walnut", None, 1.5, .42, 0, .25, {}), "walnutgrey": ("walnutgrey", None, 1.5, .4, 0, .25, {}), "bubinga": ("bubinga", None, 1.2, .2, 0, .15, {}), "bubingaedge": ("bubingaedge", None, .7, .3, 0, .3, {}),
    "alder": ("alder", None, 1.0, .33, 0, .2, {}), "pine": ("pine", None, 1.0, .5, 0, .2, {}), "birch": ("birch", None, 1.1, .4, 0, .2, {}), "teak": ("teak", None, 1.4, .45, 0, .25, {}),
    "tweed": ("tweed", None, .34, .95, 0, .6, {}), "linen": ("linen", None, .27, .95, 0, .6, {}), "maroon": ("maroon", None, .27, .95, 0, .6, {}), "black": ("black", None, .26, .9, 0, .5, {}),
    "feltgrey": ("feltgrey", None, .27, .95, 0, .6, {}), "sheet": ("sheet", None, .27, .95, 0, .4, {}), "white": ("white", None, .27, .95, 0, .4, {}), "stripes": ("stripes", None, .85, .95, 0, 0, {}), "retro": ("retro", None, .36, .9, 0, 0, {}),
    "leather": ("leather", None, .6, .42, 0, .5, {}), "blackleather": ("blackleather", None, .4, .4, 0, .4, {}),
    "grille": ("grille", None, .30, .5, .2, 0, {}), "grillewhite": ("grillewhite", None, .30, .5, 0, 0, {}), "steel": ("steel", None, .9, .34, .82, 0, {}),
    "chrome": (None, (200, 200, 202), 1, .13, 1, 0, {}), "aluminium": (None, (176, 178, 180), 1, .38, 1, 0, {}), "brass": (None, (196, 154, 82), 1, .22, 1, 0, {}), "ironblack": (None, (26, 26, 28), 1, .42, .0, 0, {}),
    "plasticblack": (None, (22, 22, 24), 1, .5, 0, 0, {}), "rubber": (None, (18, 18, 19), 1, .7, 0, 0, {}), "mesh": (None, (34, 35, 38), 1, .8, 0, 0, {"alpha": .6}), "greymetal": (None, (120, 124, 128), 1, .42, .0, 0, {}),
    "slot": (None, (22, 21, 20), 1, .9, 0, 0, {}), "cabinet": (None, (234, 230, 220), 1, .32, 0, 0, {}), "gloss": (None, (237, 233, 223), 1, .06, 0, 0, {}), "cream": (None, (226, 214, 188), 1, .4, 0, 0, {}),
    "lacquer": (None, (10, 10, 11), 1, .05, 0, 0, {}), "ivory": (None, (238, 234, 222), 1, .22, 0, 0, {}), "laminate": (None, (228, 226, 218), 1, .3, 0, 0, {}), "acwhite": (None, (222, 220, 212), 1, .45, 0, 0, {}),
    "glassblack": (None, (9, 9, 10), 1, .04, 0, 0, {}), "mirror": (None, (240, 240, 240), 1, .0, 1, 0, {}), "shade": (None, (226, 217, 196), 1, .95, 0, 0, {"trans": .35}), "blackout": (None, (196, 188, 172), 1, .95, 0, 0, {}),
    "glass": (None, (255, 255, 255), 1, 0, 0, 0, {"glass": 1}), "lamp": (None, (255, 236, 205), 1, .5, 0, 0, {"emit": 5}), "plaster": (None, (240, 238, 232), 1, .8, 0, 0, {}), "sink": (None, (168, 170, 172), 1, .25, 1, 0, {}), "panelgrey": (None, (168, 168, 162), 1, .5, 0, 0, {}),
}


def lin(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def material(name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    tex, col, size, rough, metal, bump, ex = MATS[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if tex:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(TEX + tex + ".jpg", check_existing=True)
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if bump and os.path.exists(TEX + tex + "_n.jpg"):
            n = nt.nodes.new("ShaderNodeTexImage")
            n.image = bpy.data.images.load(TEX + tex + "_n.jpg", check_existing=True)
            n.image.colorspace_settings.name = "Non-Color"
            k = nt.nodes.new("ShaderNodeNormalMap")
            k.inputs["Strength"].default_value = bump
            nt.links.new(n.outputs["Color"], k.inputs["Color"])
            nt.links.new(k.outputs["Normal"], b.inputs["Normal"])
    else:
        b.inputs["Base Color"].default_value = (*lin(col), 1)
    if ex.get("alpha"): b.inputs["Alpha"].default_value = ex["alpha"]
    if ex.get("coat"):
        b.inputs["Coat Weight"].default_value = ex["coat"]
        b.inputs["Coat Roughness"].default_value = .12
    if ex.get("emit"):
        b.inputs["Emission Color"].default_value = (*lin(col), 1)
        b.inputs["Emission Strength"].default_value = ex["emit"]
    if ex.get("trans"):
        d = nt.nodes.new("ShaderNodeBsdfTranslucent"); d.inputs[0].default_value = (*lin(col), 1)
        x = nt.nodes.new("ShaderNodeMixShader"); x.inputs[0].default_value = ex["trans"]
        o = nt.nodes["Material Output"]
        nt.links.new(b.outputs[0], x.inputs[1]); nt.links.new(d.outputs[0], x.inputs[2]); nt.links.new(x.outputs[0], o.inputs[0])
    if ex.get("glass"):                                  # thin pane: lets daylight through without noisy caustics
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); gl = nt.nodes.new("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = 0
        f = nt.nodes.new("ShaderNodeFresnel"); f.inputs[0].default_value = 1.45; lp = nt.nodes.new("ShaderNodeLightPath"); mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"
        nt.links.new(f.outputs[0], mu.inputs[0]); nt.links.new(lp.outputs["Is Camera Ray"], mu.inputs[1])
        x = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(mu.outputs[0], x.inputs[0]); nt.links.new(tr.outputs[0], x.inputs[1]); nt.links.new(gl.outputs[0], x.inputs[2])
        nt.links.new(x.outputs[0], nt.nodes["Material Output"].inputs[0])
    return m


def catmull(P, n=8, closed=False):
    P = np.asarray(P, float); k = len(P); out = []
    for i in range(k if closed else k - 1):
        a, b, c, d = (P[(i + j) % k] if closed else P[min(max(i + j, 0), k - 1)] for j in (-1, 0, 1, 2))
        for t in np.arange(n) / n:
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed: out.append(P[-1])
    return np.array(out)


def roundrect(w, h, r, n=4):
    """Rounded rectangle outline, counter-clockwise, centered."""
    r = min(r, w / 2 - 1e-4, h / 2 - 1e-4); p = []
    for cx, cy, a in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for t in np.linspace(a, a + 90, n + 1): p.append((cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t))))
    return np.array(p)


class M:
    """Collects parts, then becomes one Blender object with several materials."""

    def __init__(s, name, room):
        s.name, s.room = name, room
        s.v, s.n, s.f, s.uv, s.mi, s.mats = [], [], [], [], [], []
        s.c = 0; s.T = np.eye(4)

    def at(s, x=0, y=0, z=0, rz=0, rx=0, ry=0):
        s.T = np.array(Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(rz), 4, "Z") @ Matrix.Rotation(math.radians(ry), 4, "Y") @ Matrix.Rotation(math.radians(rx), 4, "X"))
        return s

    def _mat(s, m):
        if m not in s.mats: s.mats.append(m)
        return s.mats.index(m)

    def add(s, V, N, F, UV, mat):
        """V verts, N vertex normals, F faces (index lists), UV per face corner in meters."""
        V = np.asarray(V, float); N = np.asarray(N, float); R = s.T[:3, :3]
        s.v.append(V @ R.T + s.T[:3, 3]); s.n.append(N @ R.T); k = s._mat(mat); z = MATS[mat][2]
        for f, u in zip(F, UV):
            s.f.append([int(i) + s.c for i in f]); s.uv.append(np.asarray(u) / z); s.mi.append(k)
        s.c += len(V)

    def _boxuv(s, V, N, F, mat, grain, off):
        U = []
        for f in F:
            n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); a = int(np.argmax(abs(n))); o = [i for i in range(3) if i != a]
            if grain in o: o = [i for i in o if i != grain] + [grain]
            U.append(V[f][:, o] + off)
        return U

    def box(s, a, b, mat, r=.003, g=None, uvoff=None):
        a, b = np.minimum(a, b).astype(float), np.maximum(a, b).astype(float); c, h = (a + b) / 2, (b - a) / 2
        if g is None: g = int(np.argmax(h))
        elif isinstance(g, str): g = "xyz".index(g)
        r = min(r, .45 * h.min() * 2 * .5) if h.min() > 0 else 0
        off = rng.random(2) * 3 if uvoff is None and MATS[mat][0] else (np.zeros(2) if uvoff is None else uvoff)
        V, N, ix = [], [], {}
        for n in range(3):
            p, q = [i for i in range(3) if i != n]
            for sg in (-1, 1):
                for i in (-1, 1):
                    for j in (-1, 1):
                        x = np.zeros(3); x[n] = sg * h[n]; x[p] = i * (h[p] - r); x[q] = j * (h[q] - r); ix[(n, sg, i, j)] = len(V); V.append(x); e = np.zeros(3); e[n] = sg; N.append(e)
        V, N = np.array(V), np.array(N); F = []
        for n in range(3):
            for sg in (-1, 1): F.append([ix[(n, sg, -1, -1)], ix[(n, sg, 1, -1)], ix[(n, sg, 1, 1)], ix[(n, sg, -1, 1)]])
        def key(n, sg, d):
            p, q = [i for i in range(3) if i != n]; return ix[(n, sg, d[p], d[q])]
        if r > 1e-6:
            for n in range(3):
                p, q = [i for i in range(3) if i != n]
                for i in (-1, 1):
                    for j in (-1, 1):
                        d0, d1 = {p: i, q: j, n: -1}, {p: i, q: j, n: 1}; F.append([key(p, i, d0), key(p, i, d1), key(q, j, d1), key(q, j, d0)])
            for i in (-1, 1):
                for j in (-1, 1):
                    for k in (-1, 1): d = {0: i, 1: j, 2: k}; F.append([key(0, i, d), key(1, j, d), key(2, k, d)])
        for i, f in enumerate(F):
            m = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
            if m @ V[f].mean(0) < 0: F[i] = f[::-1]
        s.add(V + c, N, F, s._boxuv(V, N, F, mat, g, off), mat); return s

    def mesh(s, V, F, mat, uv=None, grain=2, sharp=False, off=None):
        V = np.asarray(V, float)
        if sharp:
            nv, nf = [], []
            for f in F: nf.append(list(range(len(nv), len(nv) + len(f)))); nv.extend(V[list(f)])
            V, F = np.array(nv), nf
        N = np.zeros_like(V)
        for f in F:
            f = list(f); m = np.zeros(3)
            for i in range(1, len(f) - 1): m += np.cross(V[f[i]] - V[f[0]], V[f[i + 1]] - V[f[0]])
            N[f] += m
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        s.add(V, N, [list(f) for f in F], uv if uv is not None else s._boxuv(V, N, [list(f) for f in F], mat, grain, np.zeros(2) if off is None else off), mat); return s

    def loft(s, S, mat, caps=True, closed=False, grain=2):
        """S: list of equally long closed outlines."""
        S = [np.asarray(q, float) for q in S]; n, k = len(S[0]), len(S); V = np.concatenate([np.vstack([q, q[:1]]) for q in S]); F, U = [], []
        per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([S[k // 2], S[k // 2][:1]]), axis=0), axis=1))]); ln = np.concatenate([[0], np.cumsum([np.linalg.norm(S[i + 1].mean(0) - S[i].mean(0)) + 1e-6 for i in range(k - 1)])])
        for i in range(k if closed else k - 1):
            j = (i + 1) % k; l1 = ln[j] if j else ln[-1] + .1
            for q in range(n): F.append([i * (n + 1) + q, i * (n + 1) + q + 1, j * (n + 1) + q + 1, j * (n + 1) + q]); U.append(np.array([(per[q], ln[i]), (per[q + 1], ln[i]), (per[q + 1], l1), (per[q], l1)]))
        N = np.zeros_like(V)
        for f in F:
            m = np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[1]]); N[f] += m
        for i in range(k): a, b = i * (n + 1), i * (n + 1) + n; N[a] = N[b] = N[a] + N[b]
        flip = np.sum(N * (V - np.repeat([q.mean(0) for q in S], n + 1, axis=0))) < 0
        if flip: N = -N; F = [f[::-1] for f in F]; U = [u[::-1] for u in U]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); s.add(V, N, F, U, mat)
        if caps and not closed:
            for q, o in ((S[0], S[1]), (S[-1], S[-2])):
                d = q.mean(0) - o.mean(0); c = q.mean(0); V = np.vstack([q, c]); F = [[i, (i + 1) % n, n] for i in range(n)]
                if np.cross(V[F[0][1]] - V[F[0][0]], c - V[F[0][0]]) @ d < 0: F = [f[::-1] for f in F]
                s.mesh(V, F, mat, grain=grain)
        return s

    def tube(s, P, r, mat, n=10, smooth=0, closed=False, r2=None, up=None, ends=None):
        """Sweep an ellipse (r, r2) or a rounded bar along a path. ends=(k0,k1) tapers."""
        P = catmull(P, smooth, closed) if smooth else np.asarray(P, float); k = len(P); r2 = r if r2 is None else r2
        T = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        u = np.array(up, float) if up is not None else (np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0])); S = []
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        for i in range(k):
            x = np.cross(u, T[i]); x /= np.linalg.norm(x); y = np.cross(T[i], x)
            if up is None: u = y
            e = 1 if ends is None else ends[0] + (ends[1] - ends[0]) * i / (k - 1); S.append(P[i] + np.outer(np.cos(a), x) * r * e + np.outer(np.sin(a), y) * r2 * e)
        if closed: S.append(S[0])
        return s.loft(S, mat, caps=not closed)

    def bar(s, P, w, t, mat, up=(0, 0, 1), r=.004, smooth=0, ends=None):
        """Flat bar with rounded corners along a path: w across, t along `up`."""
        P = catmull(P, smooth) if smooth else np.asarray(P, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); q = roundrect(w, t, r, 2); S = []; up = np.array(up, float)
        for i in range(len(P)):
            x = np.cross(up, T[i]); x /= np.linalg.norm(x); y = np.cross(T[i], x); e = 1 if ends is None else ends[0] + (ends[1] - ends[0]) * i / (len(P) - 1); S.append(P[i] + np.outer(q[:, 0], x) * e + np.outer(q[:, 1], y) * e)
        return s.loft(S, mat)

    def cyl(s, a, b, r, mat, r1=None, n=20, e=.002):
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; r1 = r if r1 is None else r1; e = min(e, L / 3, r / 3, r1 / 3)
        x = np.cross([0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0], d); x /= np.linalg.norm(x); y = np.cross(d, x); t = np.linspace(0, 2 * np.pi, n, endpoint=False); c = np.outer(np.cos(t), x) + np.outer(np.sin(t), y)
        return s.loft([a + c * (r - e), a + d * e + c * r, b - d * e + c * r1, b + c * (r1 - e)], mat)

    def lathe(s, prof, mat, o=(0, 0, 0), n=28):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False); return s.loft([np.column_stack([np.cos(t) * r, np.sin(t) * r, np.full(n, z)]) + o for r, z in prof], mat)

    def cushion(s, c, size, mat, r=.05, puff=.02, n=8, bend=None, grain=2):
        """Soft box: rounded edges, faces swell by `puff`. bend(V) can reshape it."""
        h = np.array(size, float) / 2; r = min(r, h.min() * .98); V, F = [], []; g = np.linspace(-1, 1, n + 1); g = np.sign(g) * abs(g) ** .8
        for a in range(3):
            p, q = [(1, 2), (2, 0), (0, 1)][a]
            for sg in (-1, 1):
                o = len(V)
                for i in g:
                    for j in g: x = np.zeros(3); x[a] = sg; x[p] = i; x[q] = j; V.append(x)
                for i in range(n):
                    for j in range(n):
                        f = [o + i * (n + 1) + j, o + (i + 1) * (n + 1) + j, o + (i + 1) * (n + 1) + j + 1, o + i * (n + 1) + j + 1]; F.append(f if sg > 0 else f[::-1])
        V = np.array(V); _, ix, inv = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); V = V[ix]; F = [[int(inv[i]) for i in f] for f in F]
        P = V * h; core = np.clip(P, -(h - r), h - r); d = P - core; L = np.linalg.norm(d, axis=1, keepdims=True); P = core + np.where(L > 1e-9, d / np.maximum(L, 1e-9) * r, 0)
        t = 1 - V ** 2
        a = int(np.argmin(h)); o = [i for i in range(3) if i != a]; P[:, a] += np.sign(V[:, a]) * abs(V[:, a]) * puff * np.sqrt(np.clip(t[:, o[0]] * t[:, o[1]], 0, 1))
        if bend is not None: P = bend(P)
        return s.mesh(P + np.array(c), F, mat, grain=grain)

    def prism(s, pts, z0, z1, mat, b=.003, grain=0):
        """Flat board from a convex outline, with softened edges."""
        P = np.asarray(pts, float); c = P.mean(0); k = 1 - b / np.maximum(np.linalg.norm(P - c, axis=1, keepdims=True), 1e-6); I = c + (P - c) * k; h = lambda q, z: np.column_stack([q, np.full(len(q), z)])
        rings = [h(I, z0), h(P, z0 + b), h(P, z1 - b), h(I, z1)]; n = len(P); s.loft(rings, mat, caps=False)
        ccw = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0
        for q, up in ((rings[-1], True), (rings[0], False)):
            f = [list(t) for t in tessellate_polygon([[tuple(v) for v in q]])]
            f = [t if (np.cross(q[t[1]] - q[t[0]], q[t[2]] - q[t[0]])[2] > 0) == up else t[::-1] for t in f]; s.mesh(q, f, mat, grain=grain)
        return s

    def quad(s, a, b, c, d, mat, grain=2, off=None):
        return s.mesh([a, b, c, d], [[0, 1, 2, 3]], mat, grain=grain, off=off)

    def done(s):
        me = bpy.data.meshes.new(s.name); V = np.concatenate(s.v); N = np.concatenate(s.n)
        me.from_pydata(V.tolist(), [], s.f); me.polygons.foreach_set("material_index", s.mi); me.polygons.foreach_set("use_smooth", [True] * len(s.f))
        for m in s.mats: me.materials.append(material(m))
        uv = me.uv_layers.new(name="UVMap"); uv.data.foreach_set("uv", np.concatenate(s.uv).ravel().astype(np.float32))
        me.normals_split_custom_set_from_vertices(N.tolist()); me.update()
        o = bpy.data.objects.new(s.name, me); o["room"] = s.room
        col = bpy.data.collections.get(s.room) or bpy.data.collections.new(s.room)
        if col.name not in bpy.context.scene.collection.children: bpy.context.scene.collection.children.link(col)
        col.objects.link(o); return o

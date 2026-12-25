"""Walls, floors, ceilings, doors, windows, trim and radiators. All sizes in meters, measured from the photo scan."""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from lib import M, tessellate_polygon

CEIL, DOOR, SILL, HEAD, RAIL = 2.88, 2.06, .58, 2.66, 2.60
ROOMS = {
    "living": [(3.73, 1.365), (8.451, 1.365), (8.451, .767), (8.66, .767), (8.66, -2.42), (8.56, -2.42), (8.56, -3.815), (4.04, -3.815), (4.04, -3.57), (3.73, -3.57)],
    "hall": [(-.11, -.165), (3.55, -.165), (3.55, 1.46), (3.118, 1.46), (3.118, 4.30), (-.11, 4.30)],
    "entry": [(-1.512, 1.70), (-.42, 1.70), (-.42, 3.017), (-1.512, 3.017)],
    "kitchen": [(-.42, -.13), (-.42, 1.52), (-2.65, 1.52), (-2.65, 1.555), (-5.47, 1.555), (-5.47, 1.27), (-5.90, 1.27), (-5.90, 1.53), (-8.07, 1.53), (-8.07, -1.215), (-8.30, -1.215), (-8.30, -3.525), (-6.30, -3.525), (-6.30, -3.45), (-5.54, -3.45), (-5.54, -3.70), (-3.70, -3.70), (-3.70, -.13)],
    "piano": [(-3.621, -.218), (-.371, -.218), (-.371, -2.558), (-1.031, -2.558), (-1.031, -3.72), (-2.72, -3.72), (-2.72, -3.609), (-3.621, -3.609)],
    "study": [(-.14, -.286), (2.688, -.286), (2.688, -1.529), (3.511, -1.529), (3.511, -3.72), (.56, -3.72), (.56, -3.521), (-.14, -3.521)],
    "bedroom": [(3.25, 3.13), (8.72, 3.13), (8.72, 5.15), (8.66, 5.15), (8.66, 6.10), (8.82, 6.10), (8.82, 7.392), (3.80, 7.392), (3.80, 5.68), (3.935, 5.68), (3.935, 5.15), (3.80, 5.15), (3.80, 4.28), (3.25, 4.28)],
}
# openings through walls: (x0, x1, y0, y1, height, room that owns the floor strip)
OPEN = [(3.55, 3.73, -.08, 1.03, DOOR + .02, "hall"), (-.42, -.11, -.08, 1.06, DOOR + .02, "hall"), (-.42, -.11, 1.86, 2.96, DOOR + .02, "entry"), (-1.35, -.53, 1.52, 1.70, DOOR + .02, "entry"),
        (-1.24, -.47, -.218, -.13, DOOR, "piano"), (1.49, 2.26, -.286, -.165, DOOR, "study"), (3.118, 3.25, 3.35, 4.11, DOOR, "bedroom")]
# windows: room, axis of the wall normal, wall face, glass side, range along the wall, panes, options
WIN = [("living", 0, 8.66, 8.89, -2.20, .20, [(-2.17, -1.64), (-1.42, -.58), (-.36, .17)], dict(shade=2.60, rad="slots")),
       ("living", 1, -3.815, -4.07, 4.98, 7.23, [(5.00, 6.00), (6.23, 7.21)], dict(shade=2.60, ac=0, rad="slots")),
       ("study", 1, -3.72, -3.93, .66, 2.99, [(.68, 1.21), (1.45, 2.25), (2.48, 2.97)], dict(shade=2.60, rad="grille", grid=True)),
       ("bedroom", 0, 8.72, 8.92, 3.17, 4.75, [(3.19, 3.98), (4.18, 4.73)], dict(shade=1.95, ac=0, rad="slots")),
       ("bedroom", 0, 8.82, 9.00, 6.24, 7.22, [(6.26, 7.20)], dict(shade=.62)),
       ("kitchen", 1, -3.70, -3.92, -5.22, -3.96, [(-5.20, -4.62), (-4.52, -3.98)], dict(shade=2.52, ac=1, rad="grille", grid=True)),
       ("kitchen", 1, -3.525, -3.88, -7.95, -6.55, [(-7.93, -7.28), (-7.18, -6.57)], dict(shade=2.54, grid=True)),
       ("piano", 1, -3.72, -3.93, -2.57, -1.24, [(-2.55, -1.95), (-1.85, -1.26)], dict(shade=2.32, ac=0, rad="slots", grid=True))]
# closed or open door leaves: name, room, hinge point, width, direction of the leaf (deg), knob side, frame
P = {k: Polygon(v) for k, v in ROOMS.items()}
SLATE = box(-8.07, -.60, -5.90, 1.53)


def wbox(w):
    r, ax, f, g, a0, a1, *_ = w
    lo, hi = min(f, g), max(f, g)
    return box(lo, a0, hi, a1) if ax == 0 else box(a0, lo, a1, hi)


def owner(x, y):
    q = Point(x, y)
    for k, p in P.items():
        if p.contains(q): return k, False
    for o in OPEN:
        if box(o[0], o[2], o[1], o[3]).buffer(1e-4).contains(q): return o[5], True
    for w in WIN:
        if wbox(w).buffer(1e-4).contains(q): return w[0], True
    d = {k: p.distance(q) for k, p in P.items()}
    return min(d, key=d.get), False


def polys(g):
    return [] if g.is_empty else [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-5]


def flat(m, poly, z, up, mat, off=(0, 0)):
    for p in polys(poly):
        rings = [[(x, y, z) for x, y in r.coords[:-1]] for r in [p.exterior, *p.interiors]]
        V = np.array([v for r in rings for v in r]); F = []
        for t in tessellate_polygon(rings):
            n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[2]
            if abs(n) > 1e-9: F.append(list(t) if (n > 0) == up else list(t)[::-1])
        m.mesh(V, F, mat, grain=0, off=np.array(off))


def walls():
    S = {k: M(f"Walls {k}", k) for k in ROOMS}; F = {k: M(f"Floor {k}", k) for k in ROOMS}; C = {k: M(f"Ceiling {k}", k) for k in ROOMS}
    zs = [0, SILL, DOOR, DOOR + .02, RAIL, HEAD, CEIL]; rooms = unary_union([p.buffer(1e-4, join_style=2) for p in P.values()]); prev = None
    for z0, z1 in zip(zs, zs[1:]):
        free = unary_union([rooms] + [box(o[0], o[2], o[1], o[3]).buffer(1e-4, join_style=2) for o in OPEN if o[4] >= z1 - 1e-6] + [wbox(w).buffer(1e-4, join_style=2) for w in WIN if SILL <= z0 + 1e-6 and z1 <= HEAD + 1e-6])
        for p in polys(free):
            for ring in [p.exterior, *p.interiors]:
                c = np.array(ring.coords); ccw = ring.is_ccw
                for a, b in zip(c, c[1:]):
                    L = np.linalg.norm(b - a)
                    if L < 2e-3: continue
                    n = np.array([-(b - a)[1], (b - a)[0]]) / L          # left of the walking direction
                    if not free.contains(Point(*((a + b) / 2 + n * .004))): n = -n
                    q = (a + b) / 2 + n * .01; k, op = owner(*q)
                    glass = any(w[0] == k and abs(((a + b) / 2)[w[1]] - w[3]) < 5e-3 and wbox(w).buffer(.01).contains(Point(*((a + b) / 2))) for w in WIN)
                    if glass: continue                                    # the window itself closes this side
                    mat = "trim" if op else ("ceiling" if z0 >= RAIL - 1e-6 else ("wall_living" if k == "living" else "wall"))
                    if k == "living" and not op: mat = "wall_living"
                    P0 = [(*a, z0), (*b, z0), (*b, z1), (*a, z1)]
                    if np.cross(np.append(b - a, 0), (0, 0, 1)) @ np.append(n, 0) < 0: P0 = P0[::-1]
                    S[k].quad(*P0, mat)
        if prev is not None:
            for g, up in ((prev.difference(free), False), (free.difference(prev), True)):
                for p in polys(g):
                    if p.area < 1e-3: continue
                    c = p.representative_point(); k, _ = owner(c.x, c.y); flat(S[k], p, z0, up, "trim")
        prev = free
    for k, p in P.items():
        own = unary_union([p] + [box(o[0], o[2], o[1], o[3]) for o in OPEN if o[5] == k])
        if k == "kitchen": flat(F[k], own.difference(SLATE), 0, True, "floor"); flat(F[k], own.intersection(SLATE), 0, True, "slate")
        else: flat(F[k], own, 0, True, "floor")
        flat(C[k], p, CEIL, False, "ceiling")
    F["kitchen"].box((-5.93, -.60, 0), (-5.885, 1.27, .006), "oakdark", .002)
    for d in (S, F, C):
        for m in d.values(): m.done()


def run(m, a, b, n, prof, mat, na=None, nb=None):
    """Sweep a molding profile [(out from wall, z)] along a straight wall piece a-b; n points into the room.
    na, nb: normals of the neighboring walls, for mitered corners."""
    a, b, n = (np.array(v, float) for v in (a, b, n)); V, F = [], []
    for e, o in ((a, na), (b, nb)):
        k = n if o is None else (n + o) / (1 + n @ o)
        for d, z in prof: V.append((*(e + k * d), z))
    k = len(prof)
    for i in range(k - 1):
        f = [i, i + 1, k + i + 1, k + i]; w = np.cross(np.subtract(V[f[1]], V[f[0]]), np.subtract(V[f[2]], V[f[0]]))
        dd, dz = prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1]                         # profiles run from top to bottom
        F.append(f if w @ np.array([*(n * -dz), dd]) > 0 else f[::-1])
    m.mesh(V, F, mat, sharp=True)
    for o in (0, k):
        q = [V[o + i] for i in range(k)]; f = list(range(k)); w = np.cross(np.subtract(q[1], q[0]), np.subtract(q[2], q[0])) @ np.append(b - a, 0) * (1 if o else -1)
        m.mesh(q, [f if w > 0 else f[::-1]], mat)


BASE = [(0, .165), (.006, .165), (.012, .157), (.012, .140), (.019, .130), (.019, .022), (.030, .018), (.030, 0)]
PICT = [(0, RAIL + .02), (.022, RAIL + .02), (.026, RAIL + .008), (.016, RAIL - .012), (.008, RAIL - .02), (0, RAIL - .02)]
CROWN = [(.115, CEIL), (.115, CEIL - .012), (.095, CEIL - .02), (.075, CEIL - .055), (.035, CEIL - .09), (.022, CEIL - .10), (.022, CEIL - .125), (0, CEIL - .13)]


def edges(k):
    c = np.array(P[k].exterior.coords)[:-1]; N = len(c); ns = []
    for i in range(N):
        a, b = c[i], c[(i + 1) % N]; n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        ns.append(n if P[k].contains(Point(*((a + b) / 2 + n * .01))) else -n)
    for i in range(N): yield c[i], c[(i + 1) % N], ns[i], ns[i - 1], ns[(i + 1) % N]


def trims(skip):
    cut0 = unary_union([box(o[0], o[2], o[1], o[3]).buffer(.10, join_style=2) for o in OPEN] + skip); cutw = unary_union([wbox(w).buffer(.10, join_style=2) for w in WIN])
    for k in ROOMS:
        m = M(f"Trim {k}", k)
        for a, b, n, na, nb in edges(k):
            l = LineString([a, b])
            for prof, cut in ((BASE, cut0), (CROWN if k == "living" else PICT, cutw if k != "living" else None)):
                g = l if cut is None else l.difference(cut)
                for s in getattr(g, "geoms", [g]):
                    if s.is_empty or s.length < .015: continue
                    c = np.array(s.coords); e = lambda p, q, w: w if np.linalg.norm(p - q) < 1e-6 else None
                    run(m, c[0], c[-1], n, prof, "trim" if prof is not PICT else "ceiling", e(c[0], a, na), e(c[-1], b, nb))
        m.done()


def casing(m, ax, f, s, a0, a1, z0, z1, w=.09, cap=True):
    """Flat casing with a raised outer band round an opening. ax: wall normal, f: face, s: +1/-1 into the room."""
    def bx(u0, u1, v0, v1, d0, d1):
        A, B = [0, 0, v0], [0, 0, v1]; A[ax], B[ax] = f + s * d0, f + s * d1; A[1 - ax], B[1 - ax] = u0, u1; m.box(A, B, "trim", .003)
    e = -.001
    for u0, u1, o in ((a0 - w, a0 + .006, -1), (a1 - .006, a1 + w, 1)):
        bx(u0, u1, z0, z1 + w, e, .016); t = (u0 - .004, u0 + .022) if o < 0 else (u1 - .022, u1 + .004); bx(*t, z0, z1 + w + .004, e, .026)
    bx(a0 - w, a1 + w, z1 - .006, z1 + w, e, .017); bx(a0 - w - .004, a1 + w + .004, z1 + w - .022, z1 + w + .004, e, .027)


def leaf(m, w, h=2.03, t=.036, knob=1, brass=True):
    """Six-panel door leaf in local space: hinge edge at x=0, leaf along +x, centered on y=0."""
    st, mid = .108, .10; rails = [(0, .20), (.86, 1.02), (1.60, 1.70), (h - .115, h)]; cw = (w - 2 * st - mid) / 2; y = t / 2
    for x0, x1 in ((0, st), (w - st, w)): m.box((x0, -y, .008), (x1, y, h), "door", .002)
    for z0, z1 in rails: m.box((st - .001, -y, max(z0, .008)), (w - st + .001, y, z1), "door", .002)
    for (_, z0), (z1, _) in zip(rails, rails[1:]):
        m.box((st + cw, -y, z0 - .001), (st + cw + mid, y, z1 + .001), "door", .002)
        for x0 in (st, st + cw + mid):
            x1 = x0 + cw; m.box((x0 - .004, -y + .011, z0 - .004), (x1 + .004, y - .011, z1 + .004), "door", 0)
            i, j = .012, .046
            for sg in (-1, 1):
                a, b = sg * (y - .0105), sg * (y - .003); V = [(x0 + i, a, z0 + i), (x1 - i, a, z0 + i), (x1 - i, a, z1 - i), (x0 + i, a, z1 - i), (x0 + j, b, z0 + j), (x1 - j, b, z0 + j), (x1 - j, b, z1 - j), (x0 + j, b, z1 - j)]
                F = [[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]; F = F if sg < 0 else [f[::-1] for f in F]; m.mesh(V, F, "door", sharp=True)
    if knob:
        x = w - .065; T = m.T.copy()
        for sg in (-1, 1):
            r = np.eye(4); r[:3, :3] = [[1, 0, 0], [0, 0, sg], [0, -sg, 0]] if sg > 0 else [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; r[:3, 3] = (x, sg * y, .93); m.T = T @ r
            m.lathe([(.001, 0), (.030, 0), (.030, .004), (.012, .008), (.010, .026), (.020, .032), (.027, .042), (.027, .052), (.018, .061), (.001, .063)], "brass" if brass else "chrome", n=20)
        m.T = T
        for z in (.22, 1.80): m.box((-.006, -y - .003, z), (.012, y + .003, z + .09), "brass", .002)


def doors():
    # name, room, hinge x, y, leaf angle, width
    L = [("Door study", "study", 2.245, -.300, 266, .745), ("Door piano room", "piano", -.485, -.232, 259, .745), ("Door bedroom", "bedroom", 3.262, 3.335, 3, .74)]
    for n, r, x, y, a, w in L:
        m = M(n, r); m.at(x, y, 0, a); leaf(m, w); m.at(); m.done()
    # closed doors sit in a shallow frame: room, wall axis, face, into-room sign, range, hinge at low end?
    C = [("Closet door hall south", "hall", 1, -.165, 1, 2.80, 3.49, 0), ("Closet door hall north", "hall", 1, 4.30, -1, 1.335, 2.06, 0), ("Closet door hall east", "hall", 0, 3.118, -1, 1.70, 2.37, 1), ("Front door", "entry", 0, -1.512, 1, 1.89, 2.80, 0),
         ("Closet door entry", "entry", 1, 3.017, -1, -1.25, -.50, 1), ("Closet door bedroom 1", "bedroom", 0, 3.80, 1, 5.74, 6.36, 0), ("Closet door bedroom 2", "bedroom", 0, 3.80, 1, 6.74, 7.30, 1), ("Bathroom door", "bedroom", 1, 3.13, 1, 6.16, 6.92, 0)]
    for n, r, ax, f, s, a0, a1, hi in C:
        m = M(n, r); w = a1 - a0 - .008
        if ax == 1: m.at(a1 - .004 if hi else a0 + .004, f + s * .004, 0, 180 if hi else 0)
        else: m.at(f + s * .004, a1 - .004 if hi else a0 + .004, 0, 270 if hi else 90)
        if n == "Front door": front(m, w)
        else: leaf(m, w)
        m.at()
        for u in (a0 - .004, a1 + .004):                                 # dark reveal round the leaf
            A, B = [0, 0, 0], [0, 0, DOOR]; A[ax], B[ax] = f + s * .001, f + s * .004; A[1 - ax], B[1 - ax] = u - .006, u + .006; m.box(A, B, "trim", 0)
        casing(m, ax, f, s, a0, a1, 0, 2.035); m.done()
    m = M("Door casings", "hall")
    for ax, f, s, a0, a1, r in ((0, 3.55, -1, -.08, 1.03, 0), (0, -.11, 1, -.08, 1.06, 0), (0, -.11, 1, 1.86, 2.96, 0), (1, -.165, 1, 1.49, 2.26, 0), (0, 3.118, -1, 3.35, 4.11, 0)): casing(m, ax, f, s, a0, a1, 0, DOOR, .085)
    m.done()
    for r, L in dict(living=[(0, 3.73, 1, -.08, 1.03)], kitchen=[(0, -.42, -1, -.08, 1.06), (1, 1.52, -1, -1.35, -.53), (1, -.13, 1, -1.24, -.47)], entry=[(0, -.42, -1, 1.86, 2.96), (1, 1.70, 1, -1.35, -.53)], piano=[(1, -.218, -1, -1.24, -.47)], study=[(1, -.286, -1, 1.49, 2.26)], bedroom=[(0, 3.25, 1, 3.35, 4.11)]).items():
        m = M(f"Door casings {r}", r)
        for q in L: casing(m, *q, 0, DOOR, .085)
        m.done()
    m = M("Sliding closet doors", "piano")                               # two overlapping leaves
    for x, y, w in ((-1.050, -3.605, .53), (-1.086, -3.115, .53)): m.at(x, y, 0, 90); leaf(m, w, 2.02, .032, 0); m.at()
    for x, y in ((-1.066, -3.17), (-1.102, -2.67)): m.cyl((x, y, .95), (x - .003, y, .95), .020, "brass")
    casing(m, 0, -1.031, -1, -3.61, -2.58, 0, 2.035, .06); m.box((-1.106, -3.61, 2.005), (-1.03, -2.58, 2.045), "trim", .003); m.done()


def front(m, w, h=2.03):
    m.box((0, -.02, .01), (w, .02, h), "door", .003)
    for z0, z1 in ((.16, .92), (1.06, h - .16)): m.box((.13, -.027, z0), (w - .13, .027, z1), "door", .006); m.box((.17, -.031, z0 + .04), (w - .17, .031, z1 - .04), "door", .008)
    for sg in (-1, 1): m.box((w - .10, sg * .02, .90), (w - .055, sg * .026, 1.12), "brass", .003); m.cyl((w - .078, sg * .026, .98), (w - .078, sg * .055, .98), .012, "brass"); m.cyl((w - .078, sg * .05, .98), (w - .078, sg * .078, .98), .027, "brass"); m.cyl((w - .078, sg * .02, 1.28), (w - .078, sg * .034, 1.28), .028, "brass")


def windows():
    for i, (room, ax, f, g, a0, a1, panes, op) in enumerate(WIN):
        m = M(f"Window {room} {i + 1}", room); gl = M(f"Glass {room} {i + 1}", room); s = 1 if f > g else -1                # s: from the glass into the room
        def bx(u0, u1, d0, d1, z0, z1, mat="trim", r=.003, o=m, gr=None):
            """d measured from the glass plane towards the room"""
            A, B = [0, 0, z0], [0, 0, z1]; A[ax], B[ax] = g + s * d0, g + s * d1; A[1 - ax], B[1 - ax] = u0, u1; o.box(A, B, mat, r, gr)
        D = abs(f - g); lo = [a0] + [q for p in panes for q in p] + [a1]
        for u0, u1 in zip(lo[::2], lo[1::2]):
            if u1 - u0 > .01: bx(u0, u1, -.02, D - .004 if .03 < u1 - u0 else .10, SILL, HEAD)
        for n, (p0, p1) in enumerate(panes):
            ac = op.get("ac") == n; zr = 1.66; e = .05
            low = 1.10 if ac else SILL                                    # a window unit holds the lower sash up
            for z0, z1, d in ((zr - .02, HEAD - .01, .025), (low, zr + .03 + (low - SILL) * .55, .062)):
                bx(p0, p1, d - .018, d + .018, z1 - .045, z1); bx(p0, p1, d - .018, d + .018, z0, z0 + (.07 if d > .05 else .045))
                bx(p0, p0 + .042, d - .018, d + .018, z0, z1); bx(p1 - .042, p1, d - .018, d + .018, z0, z1); bx(p0 + .03, p1 - .03, d - .003, d + .003, z0 + .03, z1 - .03, "glass", 0, gl)
                if op.get("grid") and d < .05:
                    w = p1 - p0
                    for t in (1 / 3, 2 / 3): bx(p0 + w * t - .009, p0 + w * t + .009, d - .010, d + .010, z0 + .03, z1 - .03)
                    bx(p0 + .03, p1 - .03, d - .010, d + .010, (z0 + z1) / 2 - .009, (z0 + z1) / 2 + .009)
            bx(p0 + .10 * (p1 - p0) + .1, p0 + .10 * (p1 - p0) + .16, .080, .092, zr + .03, zr + .045, "brass", .002) if not ac else None
            for q in (p0, p1): bx(q - .012, q + .012, .085, .105, SILL, HEAD)
            if ac:
                w = min(.60, p1 - p0 - .06); c = (p0 + p1) / 2; bx(p0 + .01, p1 - .01, .045, .06, SILL, 1.12, "trim"); bx(c - w / 2, c + w / 2, -.25, .24, .66, 1.06, "acwhite", .012)
                for q in range(9): bx(c - w / 2 + .03, c + w / 2 - .03, .238, .243, .93 + q * .0125, .937 + q * .0125, "slot", 0)
                for q in range(14): bx(c - w / 2 + .03, c + w / 2 - .03, .238, .2415, .69 + q * .0155, .699 + q * .0155, "panelgrey", 0)
            z = op.get("shade", HEAD)
            tb = [0, 0, HEAD - .035], [0, 0, HEAD - .035]
            for q, u in zip(tb, (p0 + .02, p1 - .02)): q[ax] = g + s * .13; q[1 - ax] = u
            m.cyl(*tb, .026, "shade", n=16); bx(p0 + .025, p1 - .025, .150, .1512, z, HEAD - .03, "shade" if z > .7 else "blackout", 0); bx(p0 + .025, p1 - .025, .144, .158, z - .012, z + .008, "shade", .003)
        W = .10; casing(m, ax, f, s, a0, a1, SILL - .02, HEAD, min(W, .085)); bx(a0 - W - .02, a1 + W + .02, .02, D + .055, SILL - .028, SILL + .006, r=.008); bx(a0 - W, a1 + W, D - .002, D + .018, SILL - .11, SILL - .028)
        rad = op.get("rad")
        if rad == "slots":
            u0, u1 = a0 - .03, a1 + .03; bx(u0, u1, D - .001, D + .030, .02, SILL - .028, r=.006); n = int((u1 - u0 - .16) / .030)
            for z0, z1 in ((.05, .15), (.36, .47)):
                for q in range(n): u = u0 + .08 + q * .030; bx(u, u + .012, D + .0295, D + .0305, z0, z1, "slot", 0)
        if rad == "grille":
            u0, u1 = a0 - .05, a1 + .05; bx(u0, u1, D, D + .21, .03, SILL - .03, "grille" if room == "kitchen" else "grillewhite", 0); bx(u0 - .02, u1 + .02, D - .001, D + .235, SILL - .035, SILL + .004, r=.006); bx(u0 - .01, u1 + .01, D, D + .222, 0, .06)
            for u in (u0 - .01, u1 - .03, (u0 + u1) / 2 - .02): bx(u, u + .04, D, D + .222, .02, SILL - .03)
        m.done(); gl.done()


def fixtures():
    m = M("Wall lights", "living")
    for x, y, s in ((4.72, 1.365, -1), (8.0, 1.365, -1), (8.0, -3.815, 1), (4.30, -3.815, 1)):          # half-bowl plaster sconces
        a = np.linspace(0, np.pi, 17); S = []
        for r, z in ((.018, 1.735), (.06, 1.745), (.105, 1.77), (.112, 1.785), (.125, 1.79), (.150, 1.815), (.158, 1.83), (.158, 1.84), (.145, 1.84), (.12, 1.81)): S.append(np.column_stack([x + np.cos(a) * r, y + s * np.sin(a) * r * .72, np.full(17, z)]))
        m.loft(S, "plaster", caps=False)
    m.done()
    m = M("Ceiling light hall", "hall"); m.lathe([(.001, CEIL - .001), (.155, CEIL - .001), (.155, CEIL - .02), (.15, CEIL - .03)], "brass", (1.55, 2.25, 0)); m.lathe([(.148, CEIL - .028), (.145, CEIL - .06), (.11, CEIL - .10), (.06, CEIL - .122), (.001, CEIL - .128)], "lamp", (1.55, 2.25, 0)); m.done()
    m = M("Recessed lights", "kitchen")
    for x, y in ((-7.3, .35), (-6.4, .35), (-7.3, -.95), (-6.2, -.95), (-7.3, -2.3), (-6.0, -2.3), (-4.7, -2.3), (-4.7, -.6), (-4.9, .6), (-3.3, .6), (-1.8, .6)): m.lathe([(.082, CEIL - .001), (.080, CEIL - .006), (.060, CEIL - .006), (.056, CEIL - .001)], "trim", (x, y, 0), 24); m.lathe([(.056, CEIL - .002), (.001, CEIL - .0015)], "lamp", (x, y, 0), 24)
    m.done()
    m = M("Entry light", "entry"); m.lathe([(.12, CEIL - .001), (.12, CEIL - .02)], "brass", (-.97, 2.36, 0)); m.lathe([(.115, CEIL - .018), (.10, CEIL - .06), (.05, CEIL - .085), (.001, CEIL - .09)], "lamp", (-.97, 2.36, 0)); m.done()
    m = M("Ceiling fan", "bedroom"); x, y = 6.35, 5.25                                                     # five blades with a light bowl
    m.lathe([(.001, CEIL), (.07, CEIL), (.065, CEIL - .05), (.02, CEIL - .06), (.014, CEIL - .16), (.05, CEIL - .17), (.10, CEIL - .19), (.115, CEIL - .24), (.10, CEIL - .29), (.06, CEIL - .31)], "plaster", (x, y, 0)); m.lathe([(.085, CEIL - .305), (.10, CEIL - .325), (.085, CEIL - .37), (.045, CEIL - .40), (.001, CEIL - .41)], "lamp", (x, y, 0))
    for i in range(5):
        m.at(x, y, CEIL - .25, 72 * i + 20, rx=9); m.box((.10, -.018, -.006), (.22, .018, .002), "plaster"); q = np.array([(.19, -.050), (.30, -.062), (.58, -.070), (.64, -.045), (.64, .045), (.58, .070), (.30, .062), (.19, .050)]); m.prism(q, -.004, .004, "plaster", .002)
    m.at(); m.done()
    m = M("Electrical panel", "kitchen"); m.box((-2.36, 1.49, 1.42), (-1.98, 1.521, 1.92), "panelgrey", .004); m.box((-2.32, 1.484, 1.46), (-2.02, 1.492, 1.88), "panelgrey", .003); m.box((-2.10, 1.478, 1.64), (-2.07, 1.486, 1.70), "slot"); m.done()
    S = [("hall", 1, -.165, 1, 1.35), ("hall", 1, -.165, 1, 2.42), ("hall", 1, 4.30, -1, 1.08), ("hall", 1, 4.30, -1, 2.75), ("entry", 1, 3.017, -1, -1.42), ("kitchen", 1, 1.52, -1, -1.52), ("piano", 1, -.218, -1, -1.42), ("study", 1, -.286, -1, 1.38), ("bedroom", 0, 3.80, 1, 6.55), ("living", 0, 3.73, 1, -.25)]
    for r in {s[0] for s in S}:                                                                            # switch plates
        m = M(f"Switches {r}", r)
        for q, ax, f, s, u in S:
            if q != r: continue
            for d0, d1, w, h in ((0, .006, .036, .058), (.005, .010, .017, .033)):
                A, B = [0, 0, 1.17 - h], [0, 0, 1.17 + h]; A[ax], B[ax] = f + s * d0, f + s * d1; A[1 - ax], B[1 - ax] = u - w, u + w; m.box(A, B, "trim", .002)
        m.done()


def build(skip=()):
    walls(); trims([box(*b) for b in skip]); doors(); windows(); fixtures()

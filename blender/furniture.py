"""Furniture, room by room. Positions and sizes come from the photo scan. Local space: front faces -y, floor at z=0."""
import math, os
import numpy as np
from lib import M, catmull, roundrect

HERE = os.path.dirname(os.path.abspath(__file__))
rad = math.radians


# ------------------------------------------------------------------ building blocks
def leg(m, x, y, h, mat, r0=.012, r1=.02, dx=0, dy=0, z=0):
    m.cyl((x + dx, y + dy, z), (x, y, h), r0, mat, r1, 14)


def knob(m, x, y, z, mat="chrome", r=.013):
    m.cyl((x, y, z), (x, y - .012, z), r * .45, mat, n=12); m.cyl((x, y - .010, z), (x, y - .024, z), r, mat, n=16, e=.004)


def pull(m, x, y, z, w=.10, mat="chrome", vert=False):
    a, b = ((x - w / 2, y - .022, z), (x + w / 2, y - .022, z)) if not vert else ((x, y - .022, z - w / 2), (x, y - .022, z + w / 2))
    m.cyl(a, b, .005, mat, n=10)
    for q in (a, b): m.cyl((q[0], y, q[2]), q, .004, mat, n=8)


def front(m, x0, x1, z0, z1, y, mat, t=.019, gap=.0025, g="z", r=.002):
    m.box((x0 + gap, y - t, z0 + gap), (x1 - gap, y, z1 - gap), mat, r, g)


def raised(m, x0, x1, z0, z1, y, mat="cabinet", t=.02, fr=.055, gap=.0025):
    """Cabinet door with a raised center panel, front face at y - t."""
    x0, x1, z0, z1 = x0 + gap, x1 - gap, z0 + gap, z1 - gap; f = y - t
    for a, b in (((x0, z0), (x0 + fr, z1)), ((x1 - fr, z0), (x1, z1)), ((x0 + fr - .001, z0), (x1 - fr + .001, z0 + fr)), ((x0 + fr - .001, z1 - fr), (x1 - fr + .001, z1))): m.box((a[0], f, a[1]), (b[0], y, b[1]), mat, .003)
    a0, a1, c0, c1 = x0 + fr - .002, x1 - fr + .002, z0 + fr - .002, z1 - fr + .002; m.box((a0, f + .009, c0), (a1, y, c1), mat, 0)
    i, j = .010, min(.045, (a1 - a0) * .3, (c1 - c0) * .3); p, q = f + .0088, f + .002
    V = [(a0 + i, p, c0 + i), (a1 - i, p, c0 + i), (a1 - i, p, c1 - i), (a0 + i, p, c1 - i), (a0 + j, q, c0 + j), (a1 - j, q, c0 + j), (a1 - j, q, c1 - j), (a0 + j, q, c1 - j)]; m.mesh(V, [[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], mat, sharp=True)


def carcass(m, w, d, z0, z1, mat, t=.019, back=True, top=0, y1=None):
    """Open box: sides, bottom, top and back. Front edge at y=-d/2."""
    x, y0, y1 = w / 2, -d / 2, d / 2; m.box((-x, y0, z0), (-x + t, y1, z1), mat, .0015, "z"); m.box((x - t, y0, z0), (x, y1, z1), mat, .0015, "z"); m.box((-x + t, y0, z0), (x - t, y1, z0 + t), mat, .0015, "x"); m.box((-x + (0 if top else t), y0, z1 - t), (x - (0 if top else t), y1, z1), mat, .0015, "x")
    if back: m.box((-x + t, y1 - .008, z0 + t), (x - t, y1, z1 - t), mat, 0, "z")


def solid(m, w, d, z0, z1, mat, g="z"):
    m.box((-w / 2, -d / 2, z0), (w / 2, d / 2, z1), mat, .002, g)


def bookcase(name, room, x, y, rz, w, d, h, shelves, mat, bays=1, doors=0, toe=.07, face=.03, knobs="brass"):
    m = M(name, room); m.at(x, y, 0, rz); t = .02; b = w / bays
    for k in range(bays):
        c = -w / 2 + b * (k + .5); T = m.T.copy(); m.T = T @ np.array([[1, 0, 0, c], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
        carcass(m, b - .002, d, 0, h, mat, t); m.box((-b / 2 + t, -d / 2 + .004, .001), (b / 2 - t, -d / 2 + .02, toe), mat, .001, "x")
        for s in (-1, 1): m.box((s * (b / 2 - .001), -d / 2 - .012, 0), (s * (b / 2 - face - .008), -d / 2 + .004, h), mat, .002, "z")
        m.box((-b / 2 + face, -d / 2 - .012, h - .05), (b / 2 - face, -d / 2 + .004, h), mat, .002, "x"); m.box((-b / 2 + face, -d / 2 - .012, 0), (b / 2 - face, -d / 2 + .004, toe), mat, .002, "x")
        for z in shelves: m.box((-b / 2 + t, -d / 2 + .004, z - .022), (b / 2 - t, d / 2 - .008, z), mat, .002, "x")
        if doors:
            z1 = doors
            for s in (-1, 1): front(m, min(0, s * (b / 2 - face)), max(0, s * (b / 2 - face)), toe + .005, z1, -d / 2 - .004, mat, .016); knob(m, s * .035, -d / 2 - .02, z1 - .12, knobs, .012)
        m.T = T
    m.box((-w / 2 - .012, -d / 2 - .022, h), (w / 2 + .012, d / 2, h + .022), mat, .004, "x"); m.at(); return m.done()


def chest(name, room, x, y, rz, w, d, h, rows, mat, z0=.06, top=.022, over=.012, kn=None, legs=None, inset=.0, split=None, pulls=None, topmat=None):
    """Chest of drawers. rows: drawer heights from the top down (relative)."""
    m = M(name, room); m.at(x, y, 0, rz); solid(m, w, d - .02, z0, h - top, mat); m.box((-w / 2 - over, -d / 2 - over, h - top), (w / 2 + over, d / 2, h), topmat or mat, .004, "x")
    if legs: [leg(m, sx * (w / 2 - .05), sy * (d / 2 - .05), z0 + .002, legs, .011, .018) for sx in (-1, 1) for sy in (-1, 1)]
    elif z0 > 0: m.box((-w / 2 + .01, -d / 2 + .03, 0), (w / 2 - .01, d / 2 - .01, z0 + .001), mat, .001, "x")
    H = h - top - z0; z = h - top; f = -d / 2 + .01
    for r in np.array(rows) / sum(rows) * H:
        n = split or 1
        for i in range(n):
            a = -w / 2 + inset + (w - 2 * inset) * i / n; b = -w / 2 + inset + (w - 2 * inset) * (i + 1) / n; front(m, a, b, z - r, z, f, mat, .018, .003, "x")
            if kn:
                for s in ((-.27, .27) if b - a > .4 else (0,)): knob(m, (a + b) / 2 + s * (b - a), f - .018, z - r / 2, kn)
            if pulls == "groove": m.box((a + .02, f - .0185, z - .022), (b - .02, f - .012, z - .006), "slot", 0)
        z -= r
    m.at(); return m.done()


def star_base(m, h, mat="aluminium", r=.31, casters=True, turn=0):
    m.cyl((0, 0, .10), (0, 0, h), .025, mat); m.cyl((0, 0, .075), (0, 0, .13), .036, mat)
    for i in range(5):
        a = rad(72 * i + turn); c, s = math.cos(a), math.sin(a); m.bar([(c * .02, s * .02, .115), (c * r * .5, s * r * .5, .100), (c * r, s * r, .075)], .036, .022, mat, r=.008, smooth=3, ends=(1.15, .75))
        if casters:
            m.cyl((c * r, s * r, .05), (c * r, s * r, .08), .008, "chrome", n=10); t = a + .9
            for k in (-1, 1): o = np.array([-math.sin(t), math.cos(t), 0]) * .014 * k; p = np.array([c * r + math.cos(t) * .012, s * r + math.sin(t) * .012, .028]) + o; m.cyl(p - o * .55, p + o * .55, .028, "rubber", n=16, e=.004)


# ------------------------------------------------------------------ seating
def armchair(name, room, x, y, rz, mat, w=.78, d=.78, h=.82, legs="walnut"):
    """Compact upholstered armchair with rounded track arms and tapered legs."""
    m = M(name, room); m.at(x, y, 0, rz); s = w - .26
    m.cushion((0, -.02, .255), (w - .10, d - .16, .15), mat, .035, .0, 6); m.cushion((0, -.075, .385), (s + .015, d - .22, .155), mat, .05, .022, 10)
    def back(P): q = P.copy(); t = (P[:, 2] + .30) / .60; q[:, 1] += .15 * t - .035 * (P[:, 0] / (w / 2)) ** 2 * 1.4; q[:, 0] *= 1 + .05 * t; return q
    m.cushion((0, d / 2 - .20, .53), (w - .13, .15, .60), mat, .06, .02, 12, back)
    for k in (-1, 1):
        def arm(P, k=k): q = P.copy(); t = P[:, 1] / d; q[:, 0] += k * .018 * (P[:, 2] / .2 + 1); q[:, 2] += np.where(P[:, 2] > 0, .055 * (t + .5) ** 2, 0); return q
        m.cushion((k * (w / 2 - .075), -.035, .40), (.105, d - .13, .40), mat, .048, .008, 10, arm)
    for sx in (-1, 1): leg(m, sx * (w / 2 - .11), -d / 2 + .13, .20, legs, .011, .021, sx * .03, -.03); leg(m, sx * (w / 2 - .12), d / 2 - .15, .20, legs, .011, .021, sx * .02, .05)
    m.at(); return m.done()


def wing_chair():
    m = M("Wing armchair", "living"); m.at(4.27, -.44, 0, 73); w = .80
    m.cushion((0, .0, .285), (.62, .62, .13), "tweed", .04, 0, 6); m.cushion((0, -.05, .41), (.56, .62, .16), "tweed", .055, .025, 10)
    def back(P): q = P.copy(); t = (P[:, 2] + .36) / .72; u = P[:, 0] / .36; q[:, 1] += .25 * t - .13 * u ** 2 * (.35 + t * .9); q[:, 0] *= .84 + .24 * t - .10 * np.clip(t - .8, 0, 1); return q
    m.cushion((0, .235, .65), (.72, .12, .74), "tweed", .055, .018, 14, back)
    for k in (-1, 1):
        def arm(P, k=k): q = P.copy(); t = P[:, 1] / .62; q[:, 0] += k * (.05 * (P[:, 2] / .17 + 1) + .02 * np.cos(t * 2)); q[:, 2] += np.where(P[:, 2] > -.05, .07 * (t + .5), 0) - .02; return q
        m.cushion((k * .325, -.02, .42), (.095, .64, .34), "tweed", .046, .008, 10, arm)
    for sx in (-1, 1): leg(m, sx * .25, -.24, .24, "ironblack", .013, .022, sx * .06, -.07); leg(m, sx * .24, .24, .24, "ironblack", .013, .022, sx * .05, .10)
    m.at(); m.done()
    m = M("Ottoman", "living"); m.at(5.02, -.67, 0, 73)
    def top(P): q = P.copy(); q[:, 2] += .05 * (P[:, 1] / .27) * .5 + .02 * (P[:, 1] / .27) ** 2; return q
    m.cushion((0, 0, .345), (.60, .54, .125), "tweed", .05, .018, 10, top)
    for sx in (-1, 1):
        for sy in (-1, 1): leg(m, sx * .22, sy * .18, .30, "ironblack", .012, .022, sx * .05, sy * .09)
    m.at(); m.done()


def recliner():
    m = M("Recliner", "living"); m.at(5.83, .66, 0, 48); p0 = np.array([0, .13, .385])
    def pad(c, size, tilt, puff=.022, r=.05, n=8):
        t = rad(tilt)
        def b(P): q = P.copy(); q[:, 1] = P[:, 1] * math.cos(t) - P[:, 2] * math.sin(t); q[:, 2] = P[:, 1] * math.sin(t) + P[:, 2] * math.cos(t); return q
        m.cushion(c, size, "black", r, puff, n, b)
    q = lambda u, n: .011 * abs(np.sin(u * n)) ** .6                                                     # stitched channels
    def seat(P): t = rad(-6); z = P[:, 2] + np.where(P[:, 2] > 0, q(P[:, 1] / .56 * np.pi + np.pi / 2, 3) - .008, 0); o = P.copy(); o[:, 1] = P[:, 1] * math.cos(t) - z * math.sin(t); o[:, 2] = P[:, 1] * math.sin(t) + z * math.cos(t); o[:, 2] -= 1.1 * np.clip(-P[:, 1] - .20, 0, 1) ** 2; return o
    m.cushion((0, -.13, .405), (.55, .56, .125), "black", .052, .018, 22, seat)
    def back(P):
        y = P[:, 1] - np.where(P[:, 1] < 0, q(P[:, 2] / .66 * np.pi * 4 + np.pi / 2, 1) - .008, 0) - .05 * np.exp(-((P[:, 2] - .255) / .10) ** 2) * (P[:, 1] < 0); u = (P[:, 2] + .33) / .66; t = np.radians(-22 - 6 * u); o = P.copy(); o[:, 0] *= 1 - .07 * u; o[:, 1] = y * np.cos(t) - P[:, 2] * np.sin(t); o[:, 2] = y * np.sin(t) + P[:, 2] * np.cos(t); return o
    m.cushion((0, .285, .70), (.55, .125, .66), "black", .055, .015, 26, back)
    for k in (-1, 1):                                                        # bent wooden arms on a steel strap
        a = catmull([(k * .335, .20, .36), (k * .345, .24, .55), (k * .345, .12, .635), (k * .345, -.10, .61), (k * .345, -.33, .555), (k * .345, -.385, .48), (k * .335, -.33, .40)], 7); m.bar(a, .046, .016, "oakdark", up=(k * .001, .5, .5), r=.005)
        m.bar(catmull([(k * .335, .20, .365), (k * .30, .05, .32), (k * .30, -.18, .325), (k * .335, -.33, .40)], 6), .035, .008, "chrome", up=(0, .1, 1), r=.003)
    m.box((-.30, -.12, .305), (.30, -.07, .325), "ironblack", .004); m.box((-.30, .03, .305), (.30, .08, .325), "ironblack", .004); m.cyl((0, -.02, .05), (0, -.02, .31), .028, "chrome")
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False); m.tube(np.column_stack([np.cos(t) * .29, np.sin(t) * .29 - .02, np.full(48, .018)]), .017, "chrome", 10, closed=True)
    for i in range(4): a = rad(45 + 90 * i); m.bar([(0, -.02, .062), (math.cos(a) * .15, math.sin(a) * .15 - .02, .045), (math.cos(a) * .285, math.sin(a) * .285 - .02, .026)], .034, .012, "chrome", r=.004, smooth=3)
    m.at(); m.done()


def shell_chair():
    m = M("Desk chair living room", "living"); m.at(7.60, .33, 0, 165)
    m.cushion((0, -.01, .465), (.52, .50, .095), "feltgrey", .045, .02, 10); R = .30
    def wrap(P):
        a = P[:, 0] / R; t = (P[:, 2] + .23) / .46; r = R + P[:, 1] + .035 * t; q = P.copy(); q[:, 0] = np.sin(a) * r; q[:, 1] = np.cos(a) * r; q[:, 2] = P[:, 2] * (1 - .32 * np.clip(abs(a) - .75, 0, 1.2) / 1.2) - .06 * np.clip(abs(a) - .75, 0, 1.2) / 1.2; return q
    m.cushion((0, -.02, .655), (1.14, .05, .46), "feltgrey", .024, .006, 20, wrap); m.cyl((0, 0, .38), (0, 0, .42), .10, "ironblack"); star_base(m, .39, "chrome", .31, turn=18); m.at(); m.done()


def aeron():
    m = M("Office chair", "study"); m.at(2.33, -2.18, 0, 122); star_base(m, .36, "aluminium", .32, turn=10); m.box((-.13, -.14, .35), (.13, .16, .40), "greymetal", .02)
    def sheet(f, nu, nv, t, mat):
        V, F = [], []; N = (nu + 1) * (nv + 1)
        for k in (0, 1):
            for i in range(nu + 1):
                for j in range(nv + 1): V.append(f(i / nu * 2 - 1, j / nv, k * t))
        for i in range(nu):
            for j in range(nv): a, b, c, d = i * (nv + 1) + j, (i + 1) * (nv + 1) + j, (i + 1) * (nv + 1) + j + 1, i * (nv + 1) + j + 1; F += [[a, b, c, d], [N + d, N + c, N + b, N + a]]
        m.mesh(V, F, mat)
    seat = lambda u, v, t: (u * (.255 - .03 * (v - .5) ** 2), -.25 + v * .46, .455 + .045 * u ** 2 - .05 * max(0, .28 - v) ** 1.2 * 3 + .02 * v - t)
    back = lambda u, v, t: (u * (.20 + .085 * math.sin(math.pi * min(1, v * .80 + .10))), .235 + .16 * v + .05 * math.sin(v * 3.1) * -1 - .055 * u * u + t, .50 + .56 * v)
    sheet(seat, 14, 14, .006, "mesh"); sheet(back, 14, 18, .006, "mesh")
    rim = lambda f, r: m.tube([f(u, v, .003) for u, v in [(q, 0) for q in np.linspace(-1, 1, 9)] + [(1, q) for q in np.linspace(.08, .92, 12)] + [(q, 1) for q in np.linspace(1, -1, 9)] + [(-1, q) for q in np.linspace(.92, .08, 12)]], r, "plasticblack", 8, closed=True)
    rim(seat, .013); rim(back, .013); m.bar([(0, .10, .40), (0, .27, .43), (0, .33, .58), (0, .37, .78)], .05, .02, "greymetal", up=(1, 0, 0), r=.006, smooth=5); m.tube([(-.20, .315, .72), (0, .375, .75), (.20, .315, .72)], .016, "plasticblack", 10, smooth=6)
    for k in (-1, 1):
        m.tube([(k * .16, .17, .42), (k * .29, .20, .46), (k * .315, .17, .60), (k * .315, .10, .655)], .014, "greymetal", 10, smooth=5); m.cushion((k * .315, .0, .672), (.085, .27, .032), "plasticblack", .015, .004, 8)
    m.at(); m.done()


def leather_chair(x, y, rz, i):
    m = M(f"Leather dining chair {i}", "kitchen"); m.at(x, y, 0, rz); W = "walnutgrey"
    for k in (-1, 1):
        X = k * .265; m.bar([(X, -.23, 0), (X, -.19, .32), (X, -.165, .62)], .030, .040, W, up=(0, 1, 0), r=.006, ends=(.75, 1)); m.bar([(X, .29, 0), (X, .20, .34), (X, .175, .60)], .030, .042, W, up=(0, 1, 0), r=.006, ends=(.75, 1))
        m.bar([(X, -.27, .628), (X, .0, .628), (X, .24, .612)], .062, .024, W, r=.006); m.bar([(X, -.205, .37), (X, .20, .355)], .022, .05, W, r=.004)
        m.bar([(k * .235, .20, .40), (k * .235, .245, .60), (k * .235, .275, .76)], .022, .035, W, up=(0, 1, 0), r=.005)
    m.box((-.265, -.215, .345), (.265, -.18, .395), W, .004); m.box((-.265, .175, .33), (.265, .21, .38), W, .004); m.cushion((0, -.005, .425), (.49, .45, .075), "leather", .03, .014, 10)
    def b(P): q = P.copy(); q[:, 1] += .23 * P[:, 2] - .025 * (P[:, 0] / .25) ** 2; return q
    m.cushion((0, .235, .685), (.52, .055, .20), "leather", .026, .010, 10, b); m.at(); return m.done()


def curved_chair(name, room, x, y, rz, wood, seat, arms=True):
    """Danish style chair with a bent top rail."""
    m = M(name, room); m.at(x, y, 0, rz)
    for k in (-1, 1):
        m.tube([(k * .235, -.215, 0), (k * .24, -.21, .43), (k * .255, -.20, .64 if arms else .45)], .017, wood, 12, smooth=4, ends=(.7, 1)); m.tube([(k * .205, .25, 0), (k * .20, .20, .42), (k * .215, .235, .66), (k * .21, .265, .74)], .017, wood, 12, smooth=4, ends=(.7, 1)); m.bar([(k * .235, -.20, .40), (k * .20, .19, .39)], .02, .05, wood, r=.005)
        if arms: m.bar(catmull([(k * .26, -.225, .652), (k * .285, -.05, .660), (k * .262, .13, .685), (k * .22, .235, .715)], 5), .045, .022, wood, r=.008, ends=(1, .8))
    m.box((-.235, -.215, .375), (.235, -.19, .425), wood, .004); m.box((-.20, .18, .365), (.20, .205, .415), wood, .004); m.cushion((0, -.005, .44), (.465, .41, .055), seat, .025, .012, 8)
    m.bar(catmull([(-.225, .235, .735), (-.13, .285, .745), (0, .302, .75), (.13, .285, .745), (.225, .235, .735)], 6), .020, .085, wood, r=.008); m.at(); return m.done()


# ------------------------------------------------------------------ rooms
def living():
    m = M("Sofa", "living"); m.at(4.215, -2.475, 0, 90); W, D = 2.16, .90
    m.cushion((0, .0, .235), (W - .03, D - .05, .20), "linen", .03, 0, 8); m.cushion((0, -.075, .395), (W - .20, .70, .15), "linen", .045, .015, 16)
    def back(P): q = P.copy(); q[:, 1] += .22 * (P[:, 2] + .2); return q
    m.cushion((0, D / 2 - .13, .52), (W - .03, .14, .54), "linen", .05, .006, 14, back)
    for s in (-1, 1):
        def bc(P): q = P.copy(); q[:, 1] += .26 * (P[:, 2] + .17); return q
        m.cushion((s * .485, .165, .60), (.955, .15, .34), "linen", .06, .03, 12, bc)
        def arm(P, s=s): q = P.copy(); t = P[:, 1] / D + .5; q[:, 0] += s * .05 * (P[:, 2] / .2 + 1) * .5; q[:, 2] += np.where(P[:, 2] > 0, .12 * t ** 1.5, 0); return q
        m.cushion((s * (W / 2 - .055), -.01, .365), (.105, D - .05, .43), "linen", .045, .005, 12, arm)
        for y in (-.36, .34): leg(m, s * (W / 2 - .13), y, .145, "ironblack", .014, .024)
    m.at(); m.done()
    for i, (x, y, r, k, h) in enumerate(((4.14, -1.13, 0, .335, .495), (4.93, -3.52, 60, .215, .475))):                   # rounded triangle tables
        m = M(f"Side table {i + 1}", "living"); m.at(x, y, 0, r); q = catmull([(k * 1.02 * math.cos(rad(a)) * f, k * 1.02 * math.sin(rad(a)) * f) for a, f in ((30, .72), (75, .97), (105, .97), (150, .72), (195, .97), (225, .97), (270, .72), (315, .97), (345, .97))], 6, True); m.prism(q, h - .022, h, "walnutgrey", .006)
        for a in (90, 210, 330): c, s = math.cos(rad(a)), math.sin(rad(a)); leg(m, c * k * .55, s * k * .55, h - .02, "walnutgrey", .011, .018, c * k * .28, s * k * .28)
        m.at(); m.done()
    wing_chair(); recliner(); shell_chair()
    m = M("Secretary desk", "living"); m.at(7.29, 1.145, 0, 0); w, d = .88, .42; solid(m, w, d - .02, .17, 1.06, "cherry"); m.box((-w / 2 - .004, -d / 2 - .008, 1.055), (w / 2 + .004, d / 2, 1.08), "cherry", .004, "x"); f = -d / 2 + .01
    front(m, -w / 2 + .012, w / 2 - .012, .745, 1.045, f, "cherry", .018, .003, "x"); m.box((-.05, f - .022, 1.022), (.05, f - .016, 1.034), "brass", .002); front(m, -w / 2 + .012, -.04, .185, .735, f, "cherry"); knob(m, -.075, f - .018, .56, "brass", .010)
    for z0, z1 in ((.185, .435), (.445, .585), (.595, .735)): front(m, -.03, w / 2 - .012, z0, z1, f, "cherry", .018, .003, "x"); [knob(m, x, f - .018, (z0 + z1) / 2, "brass", .010) for x in (.09, .31)]
    for sx in (-1, 1):
        for sy in (-1, 1): leg(m, sx * (w / 2 - .06), sy * (d / 2 - .06), .175, "cherry", .011, .019, sx * .02, sy * .015)
    m.at(); m.done()
    m = M("Media cart", "living"); m.at(7.935, -2.035, 0, -90); w, d = 1.63, .44                                         # plywood boards on aluminium posts
    for z0, z1, g in ((.485, .51, "birch"), (.085, .11, "birch")): m.box((-w / 2, -d / 2, z0), (w / 2, d / 2, z1), g, .003, "x")
    X = (-w / 2 + .03, -.27, .27, w / 2 - .03)
    for x in X:
        for y in (-d / 2 + .03, d / 2 - .03): m.box((x - .015, y - .015, .11), (x + .015, y + .015, .485), "aluminium", .003); [m.box((x + a - .002, y - .0156, .11), (x + a + .002, y + .0156, .485), "slot", 0) for a in (0,)]; m.cyl((x, y, .045), (x, y, .086), .012, "greymetal", n=12); m.cyl((x - .012, y, .037), (x + .012, y, .037), .037, "greymetal", n=20, e=.006)
    for a, b, z in ((X[0], X[1], .30), (X[1], X[2], .30), (X[2], X[3], .33)): m.box((a + .015, -d / 2 + .03, z - .016), (b - .015, d / 2 - .03, z), "plasticblack", .002)
    for x in (X[0], X[3]): m.box((x - .003, -d / 2 + .045, .11), (x + .003, d / 2 - .045, .485), "mesh", 0)
    m.at(); m.done()


def hall():
    armchair("Armchair hall", "hall", .37, 1.50, 90, "maroon", .74, .78, .84)
    m = M("Patchwork chest", "hall"); m.at(.075, 3.44, 0, 90); w, d = .89, .34; solid(m, w, d - .02, .17, 1.15, "maple"); m.box((-w / 2 - .01, -d / 2 - .01, 1.145), (w / 2 + .01, d / 2, 1.17), "maple", .004, "x"); f = -d / 2 + .01
    A = [(-.435, -.165, .90, 1.135, "walnut", "x"), (-.165, .055, .965, 1.135, "walnut", "x"), (-.165, .055, .775, .955, "walnut", "x"), (-.435, -.165, .665, .89, "walnut", "x"), (-.165, -.055, .665, .765, "plasticblack", "x"), (.065, .435, .56, 1.135, "maple", "z"), (-.435, -.165, .19, .655, "maple", "z"), (-.155, .435, .19, .55, "maple", "x")]
    for i, (a, b, z0, z1, mt, g) in enumerate(A):
        front(m, a, b, z0, z1, f, mt, .018, .003, g)
        if mt != "plasticblack": knob(m, *(((a + b) / 2, f - .018, (z0 + z1) / 2) if i < 4 else [(.105, f - .018, .85), (-.205, f - .018, .56), (-.115, f - .018, .44)][i - 5]), "ironblack", .013)
    for sx in (-1, 1): [leg(m, sx * (w / 2 - .03), sy * (d / 2 - .04), .172, "ironblack", .010, .012) for sy in (-1, 1)]
    m.at(); m.done()
    m = M("Low chest hall", "hall"); m.at(.66, 4.145, 0, 0); w, d = .96, .29; solid(m, w, d - .02, .05, .785, "oakdark"); m.box((-w / 2 - .008, -d / 2 - .008, .78), (w / 2 + .008, d / 2, .80), "oakdark", .003, "x"); m.box((-w / 2 + .02, -d / 2 + .04, 0), (w / 2 - .02, d / 2 - .02, .052), "oakdark", 0)
    for s in (-1, 1): front(m, min(0, s * (w / 2 - .004)), max(0, s * (w / 2 - .004)), .06, .775, -d / 2 + .01, "oakdark"); knob(m, s * .04, -d / 2 - .008, .62, "ironblack")
    m.at(); m.done()
    m = M("Low cabinet hall", "hall"); m.at(.475, .022, 0, 180); w, d = 1.09, .36; solid(m, w, d - .02, .06, .725, "oak"); m.box((-w / 2 - .006, -d / 2 - .008, .72), (w / 2 + .006, d / 2, .742), "oak", .003, "x"); m.box((-w / 2 + .02, -d / 2 + .04, 0), (w / 2 - .02, d / 2 - .02, .062), "oak", 0)
    for i in range(3): a = -w / 2 + .004 + i * (w - .008) / 3; b = a + (w - .008) / 3; front(m, a, b, .07, .715, -d / 2 + .01, "oak"); knob(m, b - .035 if i == 0 else a + .035, -d / 2 - .008, .60, "ironblack")
    m.at(); m.done()
    m = M("Storage cubes hall", "hall"); m.at(1.255, .052, 0, 180)
    for z in (0, .395): m.cushion((0, 0, z + .20), (.42, .42, .385), "black", .018, .003, 4); m.box((-.05, -.214, z + .27), (.05, -.208, z + .29), "plasticblack", .002)
    m.at(); m.done()
    m = M("Tall cube shelf", "hall"); m.at(3.315, 1.27, 0, -90); w, d, h = .375, .385, 2.17; carcass(m, w, d, 0, h, "oak", .016)
    for i in range(1, 6): z = h * i / 6; m.box((-w / 2 + .016, -d / 2, z - .008), (w / 2 - .016, d / 2 - .008, z + .008), "oak", .0015, "x")
    for i in range(6): z = h * i / 6; m.cushion((0, .01, z + h / 12 + (.006 if i in (0, 5) else 0)), (w - .044, d - .05, h / 6 - .045), "black", .008, 0, 3); m.box((-.04, -d / 2 + .026, z + h / 12 + .08), (.04, -d / 2 + .036, z + h / 12 + .10), "slot", .002)
    m.at(); m.done()
    m = M("Step stool", "hall"); m.at(1.34, 3.86, 0, 0)
    for z, y0, y1 in ((.50, .0, .22), (.25, -.21, .01)): [m.box((-.20, y0 + (y1 - y0) * i / 2 + .004, z - .02), (.20, y0 + (y1 - y0) * (i + 1) / 2 - .004, z), "pine", .003, "x") for i in range(2)]
    for x in (-.17, .15): m.bar([(x + .01, .20, 0), (x + .01, .20, .48)], .02, .04, "pine", up=(0, 1, 0)); m.bar([(x + .01, -.20, 0), (x + .01, .02, .48)], .02, .04, "pine", up=(0, 1, 0)); m.box((x, -.18, .205), (x + .02, .20, .232), "pine", .002, "y")
    m.at(); m.done()


def study():
    m = M("Live-edge desk", "study"); L, D, h = 1.47, .82, .745; m.at(.275, -2.265, 0, 90); r = np.random.default_rng(3); xs = np.linspace(-L / 2, L / 2, 34); w1 = sum(np.sin(xs * f + p) * a for f, p, a in ((3, .4, .010), (7, 2, .006), (13, 1, .003)))
    front_e = np.column_stack([xs, -D / 2 + .012 + w1]); back_e = np.column_stack([xs[::-1], np.full(34, D / 2)])
    m.prism(np.vstack([front_e + (0, .022), back_e]), h - .05, h, "bubinga", .004, grain=0)
    S = [np.array([(x, y + .028, h - .004), (x, y + .008, h - .008), (x, y - .004, h - .026), (x, y + .012, h - .046), (x, y + .028, h - .05)]) for x, y in front_e]; m.loft(S, "bubingaedge", grain=0)
    for x in (-L / 2 + .16, L / 2 - .16): m.box((x - .035, -.24, .06), (x + .035, .24, .09), "bubinga", .004); m.box((x - .045, -.33, 0), (x + .045, .33, .062), "bubinga", .012, "y"); m.box((x - .030, -.13, .085), (x + .030, .13, .66), "bubinga", .006, "z"); m.box((x - .045, -.33, .64), (x + .045, .33, .698), "bubinga", .012, "y")
    m.box((-L / 2 + .16, -.02, .30), (L / 2 - .16, .02, .40), "bubinga", .004, "x"); m.at(); m.done()
    chest("Drawer cabinet study", "study", .22, -3.255, 90, .47, .62, .83, [1] * 8, "birch", .05, .02, .006, kn="brass")
    S = [.44, .80, 1.16, 1.50, 1.80]
    bookcase("Bookcase study west", "study", .035, -1.005, 90, 1.00, .32, 2.08, S, "oakdark"); bookcase("Bookcase study north", "study", .665, -.455, 0, .87, .31, 2.08, S, "oakdark")
    for i, (x, y, rz, h, mt) in enumerate(((1.235, -.505, 0, .67, "greymetal"), (3.02, -2.83, 270, .64, "greymetal"))):                         # steel multi-drawer cabinets
        m = M(f"Steel drawer cabinet {i + 1}", "study"); m.at(x, y, 0, rz); w, d = .28, .40; m.box((-w / 2, -d / 2 + .008, 0), (w / 2, d / 2, h), mt, .004); n = 8; H = np.array([1, 1, 1, 1, 1, 1.6, 1.6, 1.6]); z = h - .02
        for q in H / H.sum() * (h - .05): m.box((-w / 2 + .012, -d / 2 + .001, z - q + .003), (w / 2 - .012, -d / 2 + .012, z), mt, .002); m.box((-.032, -d / 2 - .006, z - q / 2 - .012), (.032, -d / 2 + .003, z - q / 2 + .010), "chrome", .002); z -= q
        m.at(); m.done()
    m = M("Standing desk", "study"); m.at(3.13, -2.33, 0, 270); m.box((-.775, -.375, .765), (.775, .375, .795), "oak", .004, "x")
    for x in (-.60, .60): m.box((x - .035, -.30, 0), (x + .035, .34, .035), "greymetal", .008); m.box((x - .040, .02, .03), (x + .040, .09, .45), "greymetal", .004); m.box((x - .032, .026, .44), (x + .032, .084, .75), "greymetal", .003); m.box((x - .03, -.28, .74), (x + .03, .30, .766), "greymetal", .003)
    m.box((-.60, .035, .70), (.60, .075, .745), "greymetal", .003); m.at(); m.done()
    m = M("Low bench study", "study"); m.at(2.66, -3.36, 0, 0); m.prism(roundrect(1.26, .40, .05, 4), .44, .465, "alder", .004); [leg(m, sx * .55, sy * .14, .442, "alder", .012, .020, sx * .04, sy * .03) for sx in (-1, 1) for sy in (-1, 1)]; m.at(); m.done()
    aeron(); armchair("Armchair study", "study", 1.29, -3.13, 180, "tweed", .76, .78, .82, "ironblack")


def cover(m, npz, mat, swap=False):
    z = np.load(f"{HERE}/{npz}.npz"); V, F, uv = z["v"], z["f"], z["uv"]; U = [uv[f][:, ::-1] if swap else uv[f] for f in F]; m.mesh(V, F.tolist(), mat, uv=U)
    N = m.n[-1] @ m.T[:3, :3]; W = V - N * .006; m.mesh(W, [f[::-1] for f in F.tolist()], mat, uv=[u[::-1] for u in U])           # underside


def bedroom():
    m = M("Bed", "bedroom"); m.at(6.265, 6.315, 0, 0); w, l = 1.53, 2.03; I = "ironblack"
    for s in (-1, 1): m.box((s * .765 - .018, -l / 2, .22), (s * .765 + .018, l / 2 + .03, .27), I, .004); m.box((s * .765 - .02, l / 2 + .015, 0), (s * .765 + .02, l / 2 + .055, 1.19), I, .004); m.box((s * .75 - .022, -l / 2, 0), (s * .75 + .022, -l / 2 + .044, .27), I, .004)
    m.box((-.765, -l / 2, .22), (.765, -l / 2 + .036, .27), I, .004); m.box((-.785, l / 2 + .012, 1.155), (.785, l / 2 + .058, 1.195), I, .005); m.box((-.765, l / 2 + .02, .66), (.765, l / 2 + .05, .69), I, .003)
    for i in range(1, 16): x = -.765 + 1.53 * i / 16; m.box((x - .007, l / 2 + .028, .68), (x + .007, l / 2 + .042, 1.16), I, .002)
    m.box((-.03, -l / 2 + .03, .19), (.03, l / 2, .24), I, .003); m.cyl((0, 0, 0), (0, 0, .2), .02, I); m.cushion((0, 0, .445), (w, l, .345), "white", .05, .008, 10); cover(m, "cover_bed", "sheet")
    for s in (-1, 1):
        def pil(P, s=s): q = P.copy(); q[:, 2] += .25 * (P[:, 1] + .1) - .02 * (P[:, 0] / .3) ** 2 + .008 * np.sin(P[:, 0] * 17 + s) * np.cos(P[:, 1] * 14); return q
        m.cushion((s * .37, l / 2 - .27, .705), (.68, .44, .17), "sheet", .075, .05, 14, pil)
    m.at(); m.done()
    for i, x in enumerate((5.17, 7.37)):
        m = M(f"Nightstand {i + 1}", "bedroom"); m.at(x, 7.19, 0, 0); m.box((-.21, -.18, .615), (.21, .18, .64), "ironblack", .004); m.box((-.185, -.155, .52), (.185, .155, .616), "ironblack", .003); front(m, -.18, .18, .525, .61, -.155, "ironblack", .012); knob(m, 0, -.167, .567, "ironblack", .011); m.box((-.18, -.15, .20), (.18, .15, .22), "ironblack", .003)
        [leg(m, sx * .172, sy * .142, .53, "ironblack", .014, .018) for sx in (-1, 1) for sy in (-1, 1)]; m.at(); m.done()
    m = M("Standing mirror", "bedroom"); m.at(4.60, 7.02, 0, 0, -9); q = roundrect(.48, 1.60, .05, 6); S = lambda k, y: np.column_stack([q[:, 0] * (1 - 2 * k / .48), np.full(len(q), y), q[:, 1] * (1 - 2 * k / 1.60) + .81]); m.loft([S(.022, -.012), S(.002, -.014), S(0, -.010), S(0, .012), S(.022, .014)], "oak", caps=False); V = S(.020, -.006); m.mesh(np.vstack([V, V.mean(0)]), [[(i + 1) % len(V), i, len(V)] if False else [i, (i + 1) % len(V), len(V)] for i in range(len(V))], "mirror"); m.mesh(np.vstack([S(.02, .010), S(.02, .010).mean(0)]), [[(i + 1) % len(V), i, len(V)] for i in range(len(V))], "oak"); m.at(4.60, 7.02)
    for s in (-1, 1): m.bar([(s * .20, .30, 0), (s * .20, .20, 1.10)], .022, .03, "oak", up=(0, 1, 0))
    m.at(); m.done()
    chest("Tall chest bedroom west", "bedroom", 4.055, 4.87, 90, .76, .46, 1.17, [.8, 1, 1, 1, 1], "oak", .06, .022, .012, pulls="groove"); chest("Tall chest bedroom south", "bedroom", 7.46, 3.37, 180, .83, .44, 1.17, [1, 1, 1, 1, 1], "oakdark", .06, .022, .012, pulls="groove")
    m = M("Sideboard bedroom", "bedroom"); m.at(5.365, 3.43, 0, 180); w, d, h = 1.53, .54, .74; solid(m, w, d - .02, .09, h - .025, "oak"); m.box((-w / 2 - .02, -d / 2 - .015, h - .027), (w / 2 + .02, d / 2, h), "oak", .005, "x"); f = -d / 2 + .01
    for a, b in ((-w / 2 + .03, -.36), (.36, w / 2 - .03)):
        for z0, z1 in ((.12, .40), (.41, .69)): front(m, a, b, z0, z1, f, "oak", .018, .003, "x"); knob(m, (a + b) / 2, f - .018, (z0 + z1) / 2, "oak", .015)
    for a, b, k in ((-.35, -.003, -.04), (.003, .35, .04)): raised(m, a, b, .12, .69, f, "oak", .018, .06); knob(m, k, f - .018, .46, "oak", .015)
    for x in (-w / 2, w / 2 - .05): [m.box((x, y, 0), (x + .05, y + .05, .10), "oak", .004, "z") for y in (-d / 2 + .01, d / 2 - .06)]
    m.at(); m.done()
    m = M("Cream cabinet bedroom", "bedroom"); m.at(8.595, 6.49, 0, -90); w, d = .72, .42; solid(m, w, d - .02, .06, 1.10, "oak"); m.box((-w / 2 - .005, -d / 2 - .005, 1.095), (w / 2 + .005, d / 2, 1.12), "oak", .003, "x"); m.box((-w / 2 + .02, -d / 2 + .04, 0), (w / 2 - .02, d / 2 - .02, .062), "oak", 0)
    for s in (-1, 1): front(m, min(0, s * (w / 2 - .02)), max(0, s * (w / 2 - .02)), .07, 1.085, -d / 2 + .01, "cream"); knob(m, s * .03, -d / 2 - .008, .92, "chrome", .009)
    m.at(); m.done()
    m = M("Printer table", "bedroom"); m.at(8.36, 3.98, 0, 0); m.box((-.29, -.25, .355), (.29, .25, .385), "pine", .005, "x")
    for sx in (-1, 1): [m.bar([(sx * .25, sy * .22, 0), (sx * .22, sy * .19, .36)], .045, .03, "pine", up=(0, 1, 0)) for sy in (-1, 1)]; m.box((sx * .22 - .012, -.19, .28), (sx * .22 + .012, .19, .355), "pine", .003, "y")
    m.at(); m.done()


def piano():
    m = M("Piano", "piano"); m.at(-.665, -1.69, 0, -90); L, w = "lacquer", 1.48                                                      # back to the wall
    m.box((-w / 2, -.02, .06), (w / 2, .285, 1.095), L, .004); m.box((-w / 2 - .012, -.055, 1.095), (w / 2 + .012, .29, 1.125), L, .006); m.box((-w / 2 + .05, -.042, .80), (w / 2 - .05, -.018, 1.06), L, .004); m.box((-w / 2 + .04, -.034, .16), (w / 2 - .04, -.018, .54), L, .004)
    for s in (-1, 1):
        x = s * (w / 2 - .028); m.box((x - .028, -.36, .60), (x + .028, .0, .755), L, .012); m.box((x - .028, -.03, 0), (x + .028, .285, .08), L, .004); m.box((x - .022, -.325, .07), (x + .022, -.275, .61), L, .006); m.box((x - .03, -.36, 0), (x + .03, .0, .075), L, .008)
    m.box((-w / 2 + .05, -.345, .585), (w / 2 - .05, .0, .635), L, .004); m.box((-w / 2 + .055, -.34, .635), (w / 2 - .055, -.325, .648), L, .003); m.box((-w / 2 + .055, -.075, .66), (w / 2 - .055, -.02, .80), L, .004)
    for s in (-1, 1): m.box((s * .672 - .055 * (1 if s > 0 else 1) + (0 if s > 0 else 0), -.325, .635), (s * .672 + .012, -.07, .672), L, .003)
    W = 1.222; k = W / 52
    for i in range(52): m.box((-W / 2 + i * k + .0006, -.318, .640), (-W / 2 + (i + 1) * k - .0006, -.07, .662), "ivory", .0012)
    for i in range(51):
        if i % 7 in (0, 2, 3, 5, 6): x = -W / 2 + (i + 1) * k; m.box((x - .0056, -.225, .660), (x + .0056, -.07, .674), "plasticblack", .002)
    m.box((-.40, -.050, .845), (.40, -.022, .857), L, .003)
    for x in (-.13, 0, .13): m.box((x - .011, -.12, .055), (x + .011, .0, .062), "brass", .003)
    for x in (-.17, .30): m.box((x - .02, -.079, .76), (x + .02, -.073, .785), "brass", .001)
    m.at(); m.done()
    m = M("Piano bench", "piano"); m.at(-1.32, -1.73, 0, -90); m.box((-.38, -.165, .40), (.38, .165, .455), L, .004); m.cushion((0, 0, .475), (.77, .34, .05), "blackleather", .02, .008, 8)
    for sx in (-1, 1): [m.bar([(sx * .345, sy * .135, 0), (sx * .345, sy * .135, .41)], .045, .045, L, up=(0, 1, 0), r=.004, ends=(.6, 1)) for sy in (-1, 1)]
    m.at(); m.done()
    m = M("Low bed", "piano"); m.at(-2.76, -1.53, 0, 0); m.cushion((0, 0, .135), (1.48, 1.96, .23), "white", .05, .006, 10); cover(m, "cover_low", "stripes", True); m.at(); m.done()
    chest("Chest piano room", "piano", -3.225, -3.355, 180, .77, .46, 1.14, [1, 1, 1, 1], "honey", .05, .025, .015, pulls="groove")
    m = M("Folding table", "piano"); m.at(-2.05, -3.335, 0, 0); m.prism(roundrect(1.44, .66, .09, 6), .705, .74, "laminate", .008)
    for sx in (-1, 1): m.tube([(sx * .50, -.24, 0), (sx * .56, -.24, .69), (sx * .56, .24, .69), (sx * .50, .24, 0)], .014, "greymetal", 10); m.tube([(sx * .513, -.24, .15), (sx * .513, .24, .15)], .010, "greymetal", 8); m.tube([(sx * .535, 0, .42), (sx * .20, 0, .70)], .009, "greymetal", 8)
    m.at(); m.done(); curved_chair("Chair piano room", "piano", -2.0, -2.90, 0, "walnut", "retro", False)


def kitchen():
    m = M("Kitchen cabinets", "kitchen"); C = "cabinet"; T = .635; f = -8.07 + .60                                                    # base run on the west wall, doors face +x
    def base(x, y, rz, w, items, d=.58, top=.875):
        m.at(x, y, 0, rz); m.box((-w / 2, -d / 2 + .02, .09), (w / 2, d / 2, top), C, .001); m.box((-w / 2, -d / 2 + .02, .60), (w / 2, -d / 2 + .04, .875), C, .001); m.box((-w / 2, -d / 2 + .07, 0), (w / 2, -d / 2 + .085, .092), C, 0); u = -w / 2; F = -d / 2 + .02
        for kind, q in items:
            if kind == "dd": raised(m, u, u + q, .70, .872, F, C, .02, .035); knob(m, u + q / 2, F - .02, .785, "chrome", .012); raised(m, u, u + q, .10, .695, F); knob(m, u + q - .03, F - .02, .64, "chrome", .012)
            if kind == "d2": [raised(m, u + q * i / 2, u + q * (i + 1) / 2, .10, .872, F) for i in (0, 1)]; [knob(m, u + q / 2 + s * .03, F - .02, .80, "chrome", .012) for s in (-1, 1)]
            if kind == "d1": raised(m, u, u + q, .10, .872, F); knob(m, u + .03, F - .02, .80, "chrome", .012)
            if kind == "blank": m.box((u, F - .018, .10), (u + q, F, .872), C, .002)
            u += q
        m.at()
    ry0, ry1 = -.17, .59                                                                                                               # range opening
    base(-7.78, (ry0 - .60) / 2, 90, ry0 + .60, [("dd", ry0 + .60)]); base(-7.78, (ry1 + .93) / 2, 90, .93 - ry1, [("dd", .93 - ry1)]); base(-7.775, 1.23, 0, .59, [("blank", .59)]); base(-7.125, 1.24, 0, .71, [("dd", .355), ("dd", .355)])
    base(-6.998, -.86, 180, .80, [("d2", .80)], .55, .665)                                                             # sink side of the peninsula, faces +y
    m.box((-8.05, -1.17, 0), (-5.94, -1.155, .875), C, .002)                                                                          # panelled back and end of the peninsula
    n = 5
    for i in range(n): a, b = -8.02 + i * 2.06 / n, -8.02 + (i + 1) * 2.06 / n; raised(m, a, b, .06, .872, -1.17, C, .018, .05)
    m.box((-5.955, -1.17, 0), (-5.935, -.585, .875), C, .002); m.at(-5.935, -.88, 0, 90); raised(m, -.28, .28, .06, .872, 0, C, .016, .06); m.at(); m.box((-5.995, -.585, .09), (-5.935, -.575, .875), C, .001)
    def upper(x, y, rz, w, z0, z1, n, d=.32):
        m.at(x, y, 0, rz); m.box((-w / 2, -d / 2 + .02, z0), (w / 2, d / 2, z1), C, .001)
        for i in range(n): raised(m, -w / 2 + w * i / n, -w / 2 + w * (i + 1) / n, z0, z1, -d / 2 + .02, C); knob(m, -w / 2 + w * (i + (.88 if i % 2 == 0 else .12)) / n, -d / 2, z0 + .05, "chrome", .012)
        m.at()
    U0, U1 = 1.36, 2.42; X = -8.07 + .16
    upper(X, (-.87 + ry0) / 2, 90, ry0 + .87, U0, U1, 2); upper(X, (ry0 + ry1) / 2, 90, ry1 - ry0, 1.82, U1, 2); upper(X, (ry1 + 1.20) / 2, 90, 1.20 - ry1, U0, U1, 2); m.box((-8.07, 1.19, U0), (-7.74, 1.53, U1), C, .001); upper(-7.26, 1.37, 0, .96, U0, U1, 3); upper(-6.345, 1.26, 0, .84, 1.84, U1, 2, .54)
    m.box((-8.07, -.89, U1), (-7.72, 1.53, U1 + .02), C, .002); m.box((-7.75, 1.17, U1), (-6.765, 1.53, U1 + .02), C, .002)          # top molding
    for a, b in (((-7.735, -.90, U1 + .015), (-7.700, 1.18, U1 + .05)), ((-7.735, 1.165, U1 + .015), (-6.765, 1.20, U1 + .05)), ((-6.785, .955, U1 + .015), (-5.90, .99, U1 + .05))): m.box(a, b, C, .010)
    for z in (U0, 1.62, 1.89, 2.16, U1 - .02):                                                                                         # open corner shelves
        a = np.linspace(0, np.pi / 2, 14); m.prism([(-8.07, -.87)] + [(-8.07 + .30 * math.sin(t), -.87 - .32 * math.cos(t)) for t in a], z, z + .02, C, .002)
    m.box((-8.07, -1.20, U0), (-8.055, -.87, U1), C, .001); m.box((-8.07, -.885, U0), (-7.76, -.87, U1), C, .001)
    m.box((-5.945, .80, 0), (-5.90, 1.53, U1 + .05), C, .002); m.box((-6.785, .94, 0), (-6.765, 1.53, U1), C, .002); m.done()
    m = M("Counters", "kitchen"); G = "granite"; z0, z1 = .875, .908; cx, cy, sw, sd = -7.02, -.86, .74, .42
    m.box((-8.07, ry1 + .002, z0), (-7.445, 1.53, z1), G, .004); m.box((-7.449, .905, z0), (-6.79, 1.53, z1), G, .004); m.box((-8.07, -.58, z0), (-7.445, ry0 - .002, z1), G, .004)
    m.box((-8.07, -1.215, z0), (cx - sw / 2, -.575, z1), G, .004); m.box((cx + sw / 2, -1.215, z0), (-5.90, -.575, z1), G, .004); m.box((cx - sw / 2 - .003, -1.215, z0), (cx + sw / 2 + .003, cy - sd / 2, z1), G, .003); m.box((cx - sw / 2 - .003, cy + sd / 2, z0), (cx + sw / 2 + .003, -.575, z1), G, .003)
    m.box((-8.07, -1.20, z1), (-8.055, ry0, 1.36), G, .002); m.box((-8.07, ry0, .90), (-8.057, ry1, 1.42), G, .001); m.box((-8.07, ry1, z1), (-8.055, 1.53, 1.36), G, .002); m.box((-8.056, 1.515, z1), (-6.785, 1.53, 1.36), G, .002); m.done()
    m = M("Sink and tap", "kitchen"); q = roundrect(sw, sd, .09, 6); R = lambda k, z: np.column_stack([q[:, 0] * (1 - 2 * k / sw) + cx, q[:, 1] * (1 - 2 * k / sd) + cy, np.full(len(q), z)]); S = [R(-.012, .876), R(.004, .874), R(.012, .78), R(.03, .70), R(.08, .685)]
    for a, b in zip(S, S[1:]):
        n = len(a); m.mesh(np.vstack([a, b]), [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)], "sink")
    m.mesh(np.vstack([S[-1], S[-1].mean(0)]), [[i, (i + 1) % n, n] for i in range(n)], "sink"); m.cyl((cx, cy, .684), (cx, cy, .689), .04, "chrome")
    m.cyl((cx - .02, -1.13, .905), (cx - .02, -1.13, .955), .026, "aluminium"); m.tube([(cx - .02, -1.13, .95), (cx - .02, -1.13, 1.20), (cx - .02, -1.08, 1.30), (cx - .02, -.99, 1.31), (cx - .02, -.93, 1.24), (cx - .02, -.92, 1.17)], .012, "aluminium", 14, smooth=8); m.cyl((cx - .02, -.922, 1.09), (cx - .02, -.919, 1.18), .017, "aluminium"); m.tube([(cx + .005, -1.13, .975), (cx + .06, -1.13, 1.0), (cx + .09, -1.13, 1.05)], .006, "aluminium", 10, smooth=5); m.done()
    m = M("Range", "kitchen"); m.at(-7.745, (ry0 + ry1) / 2, 0, 90); w = .754; m.box((-w / 2, -.30, .03), (w / 2, .32, .905), "steel", .004, "x"); m.box((-w / 2 - .001, -.325, .903), (w / 2 + .001, .285, .915), "glassblack", .003); m.box((-w / 2, .255, .91), (w / 2, .325, 1.09), "steel", .008, "x"); m.box((-.24, .249, .96), (.24, .256, 1.055), "glassblack", .002)
    [m.cyl((x, .256, 1.005), (x, .230, 1.005), .019, "steel") for x in (-.335, -.275, .275, .335)]
    m.box((-w / 2 + .004, -.335, .275), (w / 2 - .004, -.30, .885), "steel", .006, "x"); m.box((-.31, -.339, .335), (.31, -.334, .745), "glassblack", .004); m.box((-w / 2 + .004, -.33, .06), (w / 2 - .004, -.30, .265), "steel", .006, "x")
    for z in (.815, .225): m.cyl((-.32, -.375, z), (.32, -.375, z), .011, "chrome"); [m.cyl((x, -.33, z), (x, -.378, z), .008, "chrome", n=10) for x in (-.29, .29)]
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for x, y, r in ((-.19, -.17, .10), (.19, -.17, .085), (-.19, .11, .075), (.19, .11, .10)): m.tube(np.column_stack([x + np.cos(t) * r, y + np.sin(t) * r, np.full(40, .9152)]), .0012, "greymetal", 6, closed=True)
    m.at(); m.done()
    m = M("Microwave", "kitchen"); m.at(-7.87, (ry0 + ry1) / 2, 0, 90); m.box((-w / 2, -.19, 1.42), (w / 2, .20, 1.815), "steel", .005, "x"); m.box((-w / 2 + .03, -.194, 1.475), (.17, -.189, 1.765), "glassblack", .004); m.box((.235, -.194, 1.46), (w / 2 - .012, -.189, 1.79), "glassblack", .003); m.cyl((.205, -.222, 1.47), (.205, -.222, 1.77), .010, "chrome"); [m.cyl((.205, -.19, z), (.205, -.224, z), .007, "chrome", n=10) for z in (1.50, 1.74)]
    m.box((-w / 2 + .01, -.185, 1.417), (w / 2 - .01, .15, 1.424), "slot", 0); m.at(); m.done()
    m = M("Fridge", "kitchen"); m.at(-6.355, 1.165, 0, 0); w = .79; m.box((-w / 2, -.315, .02), (w / 2, .355, 1.755), "greymetal", .004)
    for z0, z1 in ((.07, 1.235), (1.245, 1.75)): m.box((-w / 2, -.385, z0), (w / 2, -.318, z1), "steel", .012, "x")
    for z0, z1 in ((.72, 1.19), (1.29, 1.62)): m.tube([(-w / 2 + .055, -.385, z0), (-w / 2 + .055, -.43, z0 + .03), (-w / 2 + .055, -.435, (z0 + z1) / 2), (-w / 2 + .055, -.43, z1 - .03), (-w / 2 + .055, -.385, z1)], .011, "chrome", 12, smooth=5)
    m.box((-w / 2 + .01, -.33, .0), (w / 2 - .01, -.30, .07), "plasticblack", .002); m.at(); m.done()
    m = M("Dishwasher", "kitchen"); m.at(-6.295, -.85, 0, 180); w = .598; m.box((-w / 2, -.262, .10), (w / 2, .26, .87), "greymetal", .002); m.box((-w / 2, -.292, .11), (w / 2, -.262, .87), "steel", .005, "x"); m.box((-w / 2 + .004, -.294, .795), (w / 2 - .004, -.290, .798), "slot", 0); m.box((-w / 2, -.22, 0), (w / 2, -.21, .11), "plasticblack", 0); m.at(); m.done()
    m = M("Tall white cabinets", "kitchen"); W = "gloss"                                                                             # pantry wall on steel legs, handles between the doors
    m.box((-5.47, 1.262, .17), (-3.92, 1.553, 2.17), W, .002); m.box((-3.92, 1.262, 1.40), (-2.73, 1.518, 2.17), W, .002); f = 1.262
    for i in range(3): a = -5.47 + 1.55 * i / 3; b = a + 1.55 / 3; front(m, a, b, .17, 1.86, f, W, .018, .0018); front(m, a, b, 1.86, 2.17, f, W, .018, .0018); [m.box((b - .035, f - .03, z), (b - .022, f - .018, z + .055), "aluminium", .002) for z in (1.02, 1.875)]
    for i in range(3): a = -3.92 + 1.19 * i / 3; b = a + 1.19 / 3; front(m, a, b, 1.40, 2.17, f, W, .018, .0018); m.box((b - .035, f - .03, 1.42), (b - .022, f - .018, 1.475), "aluminium", .002)
    for i in range(4): [m.cyl((-5.42 + i * .4833, y, 0), (-5.42 + i * .4833, y, .172), .014, "aluminium", n=14) for y in (1.30, 1.50)]
    m.done()
    m = M("Oak drawer unit", "kitchen"); m.at(-3.61, 1.375, 0, 0); carcass(m, .56, .29, .0, 1.12, "oakdark", .018); m.box((-.29, -.155, 1.12), (.29, .145, 1.14), "oakdark", .003, "x")
    for z in (.44, .82): m.box((-.262, -.14, z - .02), (.262, .137, z), "oakdark", .002, "x")
    front(m, -.262, .262, .83, 1.10, -.125, "oakdark", .016, .003, "x"); [knob(m, x, -.141, .965, "oakdark", .013) for x in (-.13, .13)]; m.at(); m.done()
    m = M("Credenza", "kitchen"); m.at(-2.42, 1.27, 0, 0); w, d, h = 1.60, .49, .79; solid(m, w, d - .02, .08, h - .03, "alder"); m.box((-w / 2 - .012, -d / 2 - .012, h - .032), (w / 2 + .012, d / 2, h), "alder", .004, "x"); m.box((-w / 2 + .02, -d / 2 + .05, 0), (w / 2 - .02, d / 2 - .02, .082), "alder", 0); f = -d / 2 + .01
    for i in range(2): [(front(m, a := -w / 2 + .012 + i * .30, a + .30, z0, z1, f, "alder", .018, .003, "x"), m.box((a + .10, f - .032, (z0 + z1) / 2 - .006), (a + .20, f - .017, (z0 + z1) / 2 + .008), "maple", .003)) for z0, z1 in ((.10, .42), (.43, .745))]
    front(m, -.185, .245, .10, .745, f, "alder"); m.box((.205, f - .032, .34), (.220, f - .017, .46), "maple", .003)
    for z0, z1 in ((.10, .36), (.37, .555), (.565, .745)): front(m, .25, w / 2 - .012, z0, z1, f, "alder", .018, .003, "x"); m.box((.47, f - .032, (z0 + z1) / 2 - .006), (.58, f - .017, (z0 + z1) / 2 + .008), "maple", .003)
    m.at(); m.done()
    bookcase("Corridor bookcases", "kitchen", -2.515, .055, 180, 2.33, .33, 1.81, [.36, .70, 1.03, 1.34, 1.58], "oakdark", 3)
    m = M("Small bench corridor", "kitchen"); m.at(-3.93, -.06, 0, 180); m.box((-.20, -.19, .40), (.20, .19, .425), "oakdark", .003, "x"); [m.box((sx * .185 - .015, -.17, 0), (sx * .185 + .015, .17, .402), "oakdark", .003, "z") for sx in (-1, 1)]; m.box((-.18, -.15, .12), (.18, .15, .14), "oakdark", .002, "x"); m.at(); m.done()
    chest("Cream chest dining", "kitchen", -3.905, -.70, -90, .66, .40, 1.10, [.75, 1, 1, 1, 1, 1], "cream", .14, .022, .008, kn="chrome", legs="aluminium", topmat="birch")
    bookcase("Dining bookcases", "kitchen", -3.90, -1.855, -90, 1.62, .39, 1.81, [.70, 1.07, 1.36, 1.60], "honey", 2, doors=.67)
    m = M("White cabinet dining", "kitchen"); m.at(-3.885, -3.0, 0, -90); w, d = .64, .36; solid(m, w, d - .02, .06, 1.12, "laminate"); m.box((-w / 2 - .004, -d / 2 - .004, 1.118), (w / 2 + .004, d / 2, 1.14), "birch", .003, "x"); m.box((-w / 2 + .02, -d / 2 + .04, 0), (w / 2 - .02, d / 2 - .02, .062), "laminate", 0)
    for s in (-1, 1): front(m, min(0, s * w / 2), max(0, s * w / 2), .07, 1.115, -d / 2 + .01, "laminate"); knob(m, s * .03, -d / 2 - .008, .80, "chrome", .010)
    m.at(); m.done()
    m = M("Walnut shelf", "kitchen"); m.at(-8.13, -2.955, 0, 90); w, d, h = 1.03, .32, 2.09; carcass(m, w, d, 0, h, "walnut", .024, back=False, top=1)                                        # staggered dividers
    Z = [.06, .43, .82, 1.20, 1.62]
    for z in Z: m.box((-w / 2 + .024, -d / 2, z - .024), (w / 2 - .024, d / 2, z), "walnut", .002, "x")
    for x, z0, z1 in ((.22, .06, .43), (-.02, .43, .82), (.24, .43, .82), (-.10, .82, 1.20), (-.26, 1.20, 1.62), (.17, 1.20, 1.62), (.20, 1.62, h - .024)): m.box((x - .012, -d / 2 + .002, z0), (x + .012, d / 2 - .002, z1 - (.024 if z1 in Z else 0)), "walnut", .002, "z")
    m.at(); m.done()
    m = M("Wire shelving", "kitchen"); m.at(-8.06, -1.83, 0, 90); w, d = .91, .45
    for sx in (-1, 1):
        for sy in (-1, 1): x, y = sx * (w / 2 - .02), sy * (d / 2 - .02); m.cyl((x, y, .10), (x, y, 1.69), .0127, "chrome", n=12); m.cyl((x, y, .06), (x, y, .11), .006, "chrome", n=8); m.cyl((x - .013, y, .045), (x + .013, y, .045), .045, "rubber", n=20, e=.006)
    for z in (.20, .56, .90, 1.28, 1.63):
        for a, b in (((-w / 2, -d / 2), (w / 2, -d / 2)), ((-w / 2, d / 2), (w / 2, d / 2)), ((-w / 2, -d / 2), (-w / 2, d / 2)), ((w / 2, -d / 2), (w / 2, d / 2))): [m.cyl((*a, z + o), (*b, z + o), .0032, "chrome", n=6, e=0.0005) for o in (0, -.028)]
        for i in range(1, 19): y = -d / 2 + d * i / 19; m.cyl((-w / 2, y, z + .004), (w / 2, y, z + .004), .0018, "chrome", n=5, e=.0003)
        for i in range(12):
            x = -w / 2 + w * i / 12; [m.cyl((x, y, z), (x + w / 24, y, z - .028), .002, "chrome", n=5, e=.0003) or m.cyl((x + w / 24, y, z - .028), (x + w / 12, y, z), .002, "chrome", n=5, e=.0003) for y in (-d / 2, d / 2)]
    m.at(); m.done()
    m = M("Storage ottoman", "kitchen"); m.at(-7.72, -3.24, 0, 0); m.cushion((0, 0, .19), (.40, .40, .37), "blackleather", .012, .002, 4); m.cushion((0, 0, .40), (.41, .41, .06), "blackleather", .02, .010, 6); m.at(); m.done()
    m = M("Dining table", "kitchen"); m.at(-5.94, -3.08, 0, 0); L, D, h = 1.36, .80, .755; x = np.linspace(-1, 1, 20); q = np.vstack([np.column_stack([x * L / 2, -D / 2 + .035 * x ** 2]), np.column_stack([x[::-1] * L / 2, D / 2 - .035 * x[::-1] ** 2])]); m.prism(q, h - .024, h, "walnutgrey", .006); m.box((-L / 2 + .16, -.27, h - .085), (L / 2 - .16, .27, h - .024), "walnutgrey", .004, "x")
    [leg(m, sx * (L / 2 - .20), sy * .27, h - .025, "walnutgrey", .014, .027, sx * .09, sy * .05) for sx in (-1, 1) for sy in (-1, 1)]; m.at(); m.done()
    leather_chair(-6.17, -2.44, 0, 1); leather_chair(-5.63, -2.48, 0, 2); curved_chair("Chair dining west", "kitchen", -7.10, -3.10, -90 + 180, "teak", "retro", True); curved_chair("Chair dining east", "kitchen", -5.12, -3.22, -90, "walnut", "leather", False)


def build():
    living(); hall(); study(); bedroom(); piano(); kitchen()

"""Make the material textures: CC0 Poly Haven scans recolored to match the photos, plus strip flooring, slate and fabric patterns."""
import cv2, numpy as np, json, os
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex/"); O = S + "out/"; os.makedirs(O, exist_ok=True)
rng = np.random.default_rng(4)
rd = lambda n: cv2.imread(S + n + ".jpg")[..., ::-1].astype(np.float32) / 255
def wr(n, im, q=93): cv2.imwrite(O + n + ".jpg", (np.clip(im, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8), [1, q])
def recolor(src, rgb, k=1.0, sat=.35, size=1024, rot=False):
    t = rd(src + "_diff"); r = rd(src + "_rough")[..., :1]; n = rd(src + "_nor")
    if src == "fabric_leather_02": t, r, n = (np.vstack([np.hstack([q, q[:, ::-1]]), np.hstack([q, q[:, ::-1]])[::-1]]) for q in (t[600:1500, 1000:1900], r[600:1500, 1000:1900], n[600:1500, 1000:1900]))
    if rot:                                                    # grain along V in every wood texture
        t = np.rot90(t).copy(); r = np.rot90(r).copy(); n = np.rot90(n).copy(); n = np.stack([1 - n[..., 1], n[..., 0], n[..., 2]], -1)
    m = t.mean((0, 1)); L = t.mean(-1, keepdims=True) / m.mean(); C = t / m
    d = np.clip(L * (1 - sat) + C * sat, .05, 4) ** k
    return [cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA) for x in (np.array(rgb, np.float32) / 255 * d, n)]
W = dict(oak=("oak_veneer_01", (198, 146, 94), .55, False), oakdark=("oak_veneer_01", (178, 114, 66), .55, False), cherry=("cherry_veneer", (164, 104, 68), 2.4, True),
         maple=("white_maple_veneer", (222, 186, 138), 1.2, True), walnut=("walnut_veneer", (104, 72, 50), 1.1, False), walnutgrey=("walnut_veneer", (112, 88, 68), 1.1, False),
         bubinga=("walnut_veneer", (88, 36, 27), 1.2, False), bubingaedge=("cherry_veneer", (184, 116, 66), 1.8, True), alder=("cherry_veneer", (190, 122, 74), 2.0, True),
         honey=("white_maple_veneer", (204, 148, 92), 1.0, True), pine=("white_maple_veneer", (210, 164, 112), 1.3, True), birch=("white_maple_veneer", (220, 186, 138), 1.0, True), teak=("oak_veneer_01", (186, 122, 72), .8, False))
for k, (s, c, p, r) in W.items():
    d, n = recolor(s, c, p, rot=r); wr(k, d); wr(k + "_n", n)
F = dict(tweed=("poly_wool_herringbone", (122, 124, 122), 1.6), linen=("rough_linen", (198, 191, 178), 1.6), maroon=("poly_wool_herringbone", (84, 60, 57), 1.5), black=("cotton_jersey", (38, 41, 49), 1.2),
         feltgrey=("poly_wool_herringbone", (128, 134, 134), 1.2), sheet=("rough_linen", (146, 160, 174), 1.0), white=("rough_linen", (226, 224, 218), .8), leather=("fabric_leather_02", (80, 53, 43), 1.0), blackleather=("brown_leather", (24, 23, 23), 1.0))
for k, (s, c, p) in F.items():
    d, n = recolor(s, c, p, sat=.0 if k != "leather" else .2, size=512 if k not in ("leather",) else 1024); wr(k, d); wr(k + "_n", n)
# tweed: a coarser woven check so it reads as cloth from a distance
t = rd("poly_wool_herringbone_diff").mean(-1); t = cv2.resize(t, (512, 512)); t /= t.mean(); y, x = np.mgrid[:512, :512]
nz = cv2.resize(rng.random((64, 64)).astype(np.float32), (512, 512), interpolation=0) * .5 + cv2.resize(rng.random((128, 128)).astype(np.float32), (512, 512), interpolation=0) * .5
wv = 1 + .22 * np.where(((x // 8) + (y // 8)) % 2, 1, -1) * (nz > .35) + .35 * (nz - .5); wr("tweed", (np.array([122, 124, 121]) / 255)[None, None] * (t * wv)[..., None])
# ---- oak strip floor: 60 boards of 57 mm, U along the boards ----
N = 4096; B = 60; M = N / (B * .057); src = rd("red_oak_veneer_diff"); src = src / src.mean((0, 1)); src2 = rd("oak_veneer_01_diff"); src2 = np.rot90(src2 / src2.mean((0, 1))).copy()
bh = N / B; floor = np.zeros((N, N, 3), np.float32); H = np.ones((N, N), np.float32); rough = np.zeros((N, N), np.float32)
base = np.array([194, 147, 93], np.float32) / 255
for b in range(B):
    y0, y1 = int(round(b * bh)), int(round((b + 1) * bh)); x = -int(rng.integers(0, int(.9 * M))); start = x; cuts = []
    while x < N:
        L = int(rng.uniform(.35, 1.35) * M); L = L if x + L < N + start - .2 * M or x + L >= N + start + 0 else N + start - x
        cuts.append((x, min(x + L, N + start))); x += L
        if x >= N + start: break
    for a, e in cuts:
        s = src if rng.random() < .88 else src2; sc = 2048 / (1.0 if s is src else 1.83) / M; w = e - a; h = y1 - y0
        sx, sy = rng.integers(0, 2048), rng.integers(0, 2048); X = ((np.arange(w) * sc + sx) % 2048).astype(int); Y = ((np.arange(h) * sc + sy) % 2048).astype(int)
        d = s[Y][:, X] ** (1.5 if s is src else .9); v = np.exp(rng.normal(0, .055)); hue = rng.normal(0, .010)
        tile = base * d * v * np.array([1 + hue, 1, 1 - hue * 1.6], np.float32); xs = np.arange(a, e) % N
        floor[y0:y1, xs] = tile; rough[y0:y1, xs] = rng.normal(0, .02); H[y0:y1, [a % N, (a + 1) % N]] = 0
    H[y0:y0 + 2] = 0
g = cv2.GaussianBlur(H, (0, 0), 1.1); floor *= (.42 + .58 * g)[..., None]; wr("floor", floor, 92)
hh = cv2.GaussianBlur(H, (0, 0), 1.6); gy, gx = np.gradient(hh); nn = np.dstack([-gx * 1.6, gy * 1.6, np.ones_like(gx)]); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); wr("floor_n", nn * .5 + .5, 92)
# ---- slate tiles for the kitchen: 20 cm module, mixed sizes ----
def fbm(n, o=6, s0=4):
    f = np.zeros((n, n), np.float32); a = 1
    for i in range(o):
        k = s0 * 2 ** i; r = rng.random((k, k)).astype(np.float32); r = np.pad(r, ((0, 1), (0, 1)), mode="wrap"); f += a * cv2.resize(r, (n + n // k, n + n // k), interpolation=cv2.INTER_CUBIC)[:n, :n]; a *= .55
    return (f - f.mean()) / f.std()
n = 2048; G = 12; c = n // G; occ = np.zeros((G, G), int); im = np.zeros((n, n, 3), np.float32); gap = np.ones((n, n), np.float32); f1, f2 = fbm(n, 7), fbm(n, 6, 3)
pal = np.array([(112, 72, 50), (96, 66, 50), (126, 80, 52), (92, 76, 62), (104, 82, 66), (120, 90, 68), (86, 60, 48)], np.float32) / 255
for j in range(G):
    for i in range(G):
        if occ[j, i]: continue
        for (w, h) in [[(2, 2), (3, 2), (2, 1), (1, 1)], [(2, 3), (2, 2), (1, 2), (1, 1)], [(2, 2), (1, 1)]][rng.integers(3)]:
            if i + w <= G and j + h <= G and not occ[j:j + h, i:i + w].any(): break
        occ[j:j + h, i:i + w] = 1; ys, xs = slice(j * c, (j + h) * c), slice(i * c, (i + w) * c); p = pal[rng.integers(len(pal))]; q = pal[rng.integers(len(pal))]
        ox, oy = rng.integers(0, n, 2); m = np.clip(.5 + .33 * np.roll(f2, (oy, ox), (0, 1))[ys, xs], 0, 1)[..., None]; im[ys, xs] = (p * (1 - m) + q * m) * (1 + .13 * np.roll(f1, (ox, oy), (0, 1))[ys, xs][..., None])
        gap[ys.start:ys.start + 5, xs] = 0; gap[ys, xs.start:xs.start + 5] = 0; gap[ys.stop - 4:ys.stop, xs] = 0; gap[ys, xs.stop - 4:xs.stop] = 0
g = cv2.GaussianBlur(gap, (0, 0), 1.2)[..., None]; im = im * g + np.array([78, 66, 56], np.float32) / 255 * (1 - g); wr("slate", im)
hh = cv2.GaussianBlur(gap, (0, 0), 2) * 2 + f1 * .10; gy, gx = np.gradient(hh); nn = np.dstack([-gx * 1.5, gy * 1.5, np.ones_like(gx)]); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); wr("slate_n", nn * .5 + .5)
# ---- black granite ----
n = 1024; r = rng.random((n, n)); sp = cv2.GaussianBlur((r > .994).astype(np.float32), (0, 0), .8) * 2.0 + cv2.GaussianBlur((rng.random((n, n)) > .985).astype(np.float32), (0, 0), 1.2) * .5
wr("granite", np.array([.030, .031, .034])[None, None] * (1 + .25 * fbm(n)[..., None]) + sp[..., None] * np.array([.20, .21, .23]))
# ---- fabrics with a pattern ----
n = 1024; pal = np.array([(52, 60, 96), (96, 120, 150), (120, 86, 122), (70, 96, 92), (150, 150, 158), (62, 48, 78), (110, 140, 120), (150, 104, 112), (84, 92, 132)], np.float32) / 255
row = np.zeros((n, 3), np.float32); y = 0; last = -1
while y < n:
    h = int(rng.integers(8, 26)); k = rng.integers(len(pal)); k = (k + 1) % len(pal) if k == last else k; row[y:y + h] = pal[k]; last = k; y += h
wv = 1 + .06 * np.where((np.mgrid[:n, :n][1] // 2 + np.mgrid[:n, :n][0] // 2) % 2, 1, -1) + .03 * fbm(n); wr("stripes", row[:, None] * wv[..., None])
n = 1024; im = np.full((n, n, 3), (92, 26, 24), np.float32) / 255; cs = [(196, 98, 38), (206, 160, 60), (150, 140, 60), (222, 200, 160), (170, 52, 34)]
c = n // 6
for j in range(6):
    for i in range(6):
        k = cs[rng.integers(5)]; cv2.rectangle(im, (i * c + 18, j * c + 18), (i * c + c - 18, j * c + c - 18), [v / 255 for v in k], -1); k = cs[rng.integers(5)]; cv2.rectangle(im, (i * c + 50, j * c + 50), (i * c + c - 50, j * c + c - 50), [v / 255 for v in k], -1)
wr("retro", im * (1 + .05 * fbm(n))[..., None])
# ---- perforated radiator grille and wire mesh ----
n = 512; g = 16; yy, xx = np.mgrid[:n, :n]; a = np.hypot((xx % g) - g / 2 + .5, (yy % g) - g / 2 + .5) < 4.6; b = np.hypot(((xx + g // 2) % g) - g / 2 + .5, ((yy + g // 2) % g) - g / 2 + .5) < 2.6
h = cv2.GaussianBlur((a | b).astype(np.float32), (0, 0), .8)[..., None]; wr("grille", np.array([176, 160, 138]) / 255 * (1 - h) + np.array([40, 33, 27]) / 255 * h)
wr("grillewhite", np.array([226, 222, 212]) / 255 * (1 - h) + np.array([58, 54, 50]) / 255 * h)
# ---- brushed steel ----
n = 1024; r = rng.random((n, 1)).astype(np.float32).repeat(n, 1); r = .6 * r + .4 * cv2.blur(rng.random((n, n)).astype(np.float32), (201, 1)); r = (r - r.mean()) / r.std(); wr("steel", (np.array([196, 196, 194]) / 255)[None, None] * (1 + .022 * r)[..., None])
print(sorted(os.listdir(O)))

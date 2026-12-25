"""Turn the baked rooms into web files: denoise the light maps, pack them as WebP, write the model and the walking map.
blender -b OUT/baked.blend --python web_export.py -- OUT WEB"""
import base64, ctypes as C, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]; sys.path.append(HERE + "/pylib")
import bpy, numpy as np
from PIL import Image
import light
OUT, WEB = sys.argv[sys.argv.index("--") + 1:][:2]; os.makedirs(WEB, exist_ok=True)
RANGE = 8.0                                       # brightest stored value; stored as (v / RANGE) ** (1 / 2.2)


def denoise(a, normal=None, where=None):
    """Intel Open Image Denoise from Blender's own library. Surface direction and position keep neighboring surfaces apart."""
    L = C.CDLL(os.path.join(os.path.dirname(bpy.app.binary_path), "lib/libOpenImageDenoise.so.2")); L.oidnNewDevice.restype = L.oidnNewFilter.restype = C.c_void_p
    d = L.oidnNewDevice(1); L.oidnCommitDevice(C.c_void_p(d)); f = L.oidnNewFilter(C.c_void_p(d), b"RT"); a = np.ascontiguousarray(a, np.float32); o = np.zeros_like(a); h, w = a.shape[:2]
    use = [(b"color", a), (b"output", o)]
    if normal is not None: use += [(b"normal", np.ascontiguousarray(normal, np.float32)), (b"albedo", np.ascontiguousarray(where, np.float32))]
    for n, p in use: L.oidnSetSharedFilterImage(C.c_void_p(f), n, p.ctypes.data_as(C.c_void_p), 3, C.c_size_t(w), C.c_size_t(h), C.c_size_t(0), C.c_size_t(0), C.c_size_t(0))
    L.oidnSetFilterBool(C.c_void_p(f), b"hdr", True)
    if normal is not None: L.oidnSetFilterBool(C.c_void_p(f), b"cleanAux", True)
    L.oidnCommitFilter(C.c_void_p(f)); L.oidnExecuteFilter(C.c_void_p(f)); m = C.c_char_p(); e = L.oidnGetDeviceError(C.c_void_p(d), C.byref(m))
    if e or o.max() <= 0: raise SystemExit(f"denoise failed: {e} {m.value}")
    return o


def guide(room, res):
    """Bake surface direction and position into the same layout as the light map."""
    o = bpy.data.objects["Room " + room]; out = []; bpy.context.scene.cycles.samples = 1
    for q in bpy.data.objects: q.select_set(q == o)
    bpy.context.view_layer.objects.active = o; o.data.uv_layers.active = o.data.uv_layers["Light"]
    for kind in ("NORMAL", "POSITION"):
        im = bpy.data.images.new("guide", res, res, float_buffer=True, alpha=False); im.colorspace_settings.name = "Non-Color"; made = []
        for m in o.data.materials: n = m.node_tree.nodes.new("ShaderNodeTexImage"); n.image = im; m.node_tree.nodes.active = n; made.append((m, n))
        bpy.ops.object.bake(type=kind, normal_space="OBJECT", use_clear=True, margin=6)
        a = np.empty(res * res * im.channels, np.float32); im.pixels.foreach_get(a); out.append(a.reshape(res, res, -1)[..., :3].copy())
        for m, n in made: m.node_tree.nodes.remove(n)
        bpy.data.images.remove(im)
    n, p = out; lo, hi = np.percentile(p, .5, axis=(0, 1)), np.percentile(p, 99.5, axis=(0, 1)); return n * 2 - 1, np.clip((p - lo) / np.maximum(hi - lo, 1e-3), 0, 1)


def load(p):
    im = bpy.data.images.load(p); im.colorspace_settings.name = "Non-Color"; w, h = im.size; a = np.empty(w * h * im.channels, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, -1)[..., :3]; bpy.data.images.remove(im); return a


def spread(a, n=40):
    """Texels that are empty or buried inside other parts take the light of their neighbors, so no dark lines bleed out."""
    have = a.max(-1) > .012; e = have.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): e &= np.roll(have, (dy, dx), (0, 1)) | ~have                 # drop the half-buried rim
    thin = have & ~e; keep = np.zeros_like(have)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): keep |= np.roll(e, (dy, dx), (0, 1))
    have = e | (thin & ~keep); a = a.copy()
    for _ in range(n):
        if have.all(): break
        s = np.zeros_like(a); c = np.zeros(have.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): r = np.roll(have, (dy, dx), (0, 1)); s += np.roll(a, (dy, dx), (0, 1)) * r[..., None]; c += r
        new = ~have & (c > 0); a[new] = s[new] / c[new][:, None]; have |= new
    a[~have] = .02; return a


enc = lambda a: (np.clip(a / RANGE, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)
light.settings(1); bpy.context.scene.cycles.use_denoising = False
for f in sorted(os.listdir(OUT)):
    if f.startswith("light_") and f.endswith(".exr"):
        a = load(f"{OUT}/{f}"); b = denoise(spread(a), *guide(f[6:-4], a.shape[0])); im = Image.fromarray(enc(b)[::-1]); n = f[6:-4]; k = 4096 if n in ("living", "kitchen", "bedroom", "hall") else 3072
        if im.width > k: im = im.resize((k, k), Image.LANCZOS)
        im.save(f"{WEB}/light_{n}.webp", quality=95, method=4)
    if f.startswith("probe_"): a = load(f"{OUT}/{f}"); Image.fromarray(np.roll(enc(a)[::-1], -a.shape[1] // 4, axis=1)).save(f"{WEB}/{f[:-4]}.webp", quality=88, method=6)
for f in sorted(os.listdir(WEB)): print(f, os.path.getsize(f"{WEB}/{f}") // 1024, "KB")

# ---- walking map: 5 cm cells, blocked where something stands between shin and head height ----
light_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Room")]; CELL = .05; lo = np.array([-8.6, -4.3]); W, H = 356, 240; block = np.zeros((H, W), bool); rng = np.random.default_rng(0)
for o in light_objs:
    me = o.data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); f = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", f); T = v[f.reshape(-1, 3)]; z0, z1 = T[..., 2].min(1), T[..., 2].max(1); T = T[(z1 > .12) & (z0 < 1.75)]
    A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; n = np.clip(np.ceil(A / .0004), 3, 60000).astype(int); i = np.repeat(np.arange(len(T)), n); r = rng.random((len(i), 2)); s = np.sqrt(r[:, :1]); p = T[i, 0] * (1 - s) + T[i, 1] * s * (1 - r[:, 1:]) + T[i, 2] * s * r[:, 1:]; p = p[(p[:, 2] > .12) & (p[:, 2] < 1.75)]
    c = ((p[:, :2] - lo) / CELL).astype(int); ok = (c >= 0).all(1) & (c[:, 0] < W) & (c[:, 1] < H); block[c[ok, 1], c[ok, 0]] = True
R = 4; pad = np.pad(block, R); fat = np.zeros_like(block)                        # keep 20 cm away from everything
for dy in range(-R, R + 1):
    for dx in range(-R, R + 1):
        if dx * dx + dy * dy <= R * R: fat |= pad[R + dy:R + dy + H, R + dx:R + dx + W]
free = np.zeros_like(fat); todo = [(int((1.0 - lo[1]) / CELL), int((1.9 - lo[0]) / CELL))]
while todo:
    y, x = todo.pop()
    if 0 <= y < H and 0 <= x < W and not fat[y, x] and not free[y, x]: free[y, x] = True; todo += [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
print("walkable", round(free.sum() * CELL ** 2, 1), "m2"); np.save(OUT + "/free.npy", free)
json.dump({"x": lo[0], "y": lo[1], "cell": CELL, "w": W, "h": H, "bits": base64.b64encode(np.packbits(free, bitorder="little")).decode()}, open(WEB + "/walk.json", "w"))

# ---- floor plan picture: straight down, cut at 2.3 m ----
light.settings(128, exposure=.2); s = bpy.context.scene; s.render.resolution_x, s.render.resolution_y = 1068, 720; cd = bpy.data.cameras.new("Plan"); cam = bpy.data.objects.new("Plan", cd); s.collection.objects.link(cam); s.camera = cam; cd.type = "ORTHO"; cd.ortho_scale = W * CELL; cam.location = (lo[0] + W * CELL / 2, lo[1] + H * CELL / 2, 8); cd.clip_start = 8 - 2.3; cd.clip_end = 20
s.render.film_transparent = True; s.render.image_settings.file_format = "PNG"; s.render.image_settings.color_mode = "RGBA"; s.render.filepath = OUT + "/plan.png"
if not bpy.data.lights: light.lights()
bpy.ops.render.render(write_still=True); Image.open(OUT + "/plan.png").save(WEB + "/plan.webp", quality=82, method=6)

# ---- model: base colors come from the textures, light from the light maps ----
for m in bpy.data.materials:
    if not m.use_nodes: continue
    nt = m.node_tree; b = nt.nodes.get("Principled BSDF"); u = nt.nodes.get("Material Output")
    if b and not any(l.from_node == b and l.to_node == u for l in nt.links): nt.links.new(b.outputs[0], u.inputs[0])
    if b:
        for l in list(b.inputs["Normal"].links): nt.links.remove(l)
        b.inputs["Coat Weight"].default_value = 0
for im in list(bpy.data.images):
    if im.source == "FILE" and im.size[0] > 1024 and "floor" not in im.name: im.scale(1024, 1024)
    elif im.source == "FILE" and "floor" in im.name and im.size[0] > 2048: im.scale(2048, 2048)
for o in bpy.data.objects: o.select_set(o.type == "MESH")
bpy.ops.export_scene.gltf(filepath=OUT + "/home_raw.glb", export_format="GLB", use_selection=True, export_apply=False, export_normals=True, export_tangents=False, export_texcoords=True, export_materials="EXPORT", export_image_format="WEBP", export_image_quality=84, export_yup=True, export_extras=False)
print("glb", os.path.getsize(OUT + "/home_raw.glb") // 1024, "KB")

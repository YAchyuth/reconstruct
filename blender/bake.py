"""Merge each room into one mesh, unwrap it for light, bake daylight and lamps into light maps, render reflections, export for the web.
blender -b home.blend --python bake.py -- OUT [samples] [room ...]"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]; sys.path.append(HERE + "/pylib")
import bpy, numpy as np, xatlas
import light
a = sys.argv[sys.argv.index("--") + 1:]; OUT = a[0]; SPP = int(a[1]) if len(a) > 1 else 512; only = a[2:]; os.makedirs(OUT, exist_ok=True)
RES = {"living": 4096, "kitchen": 4096, "bedroom": 4096, "hall": 4096, "study": 4096, "piano": 4096, "entry": 1024}
PROBE = {"living": (6.0, -1.0, 1.45), "kitchen": (-6.2, -1.7, 1.45), "bedroom": (6.0, 4.6, 1.45), "hall": (1.7, 1.6, 1.45), "study": (1.6, -1.9, 1.45), "piano": (-1.75, -1.9, 1.45), "entry": (-.95, 2.2, 1.45)}
SKIP = {"glass"}
t0 = time.time()


def gather(objs):
    P, N, U, MI, names = [], [], [], [], []
    for o in objs:
        me = o.data; me.calc_loop_triangles(); L = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get("loops", L); vi = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", vi)
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); n = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get("vector", n); uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", uv)
        m = np.empty(len(me.loop_triangles), int); me.loop_triangles.foreach_get("material_index", m); ids = []
        for s in me.materials:
            if s.name not in names: names.append(s.name)
            ids.append(names.index(s.name))
        P.append(co[vi[L]]); N.append(n.reshape(-1, 3)[L]); U.append(uv.reshape(-1, 2)[L]); MI.append(np.array(ids)[m])
    return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(MI), names


def weld(P, N, U):
    """Corners that agree in position, normal and texture position share one vertex."""
    k = np.round(np.hstack([P * 2e4, N * 200, U * 4e3])).astype(np.int64); _, ix, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); return ix, inv.ravel()


rooms = {}
for c in list(bpy.context.scene.collection.children):
    obs = [o for o in c.objects if o.type == "MESH" and not o.name.startswith("Glass")]
    if not obs: continue
    P, N, U, MI, names = gather(obs); ix, inv = weld(P, N, U); F = inv.reshape(-1, 3); ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); F, MI = F[ok], MI[ok]
    area = np.linalg.norm(np.cross(P[ix][F[:, 1]] - P[ix][F[:, 0]], P[ix][F[:, 2]] - P[ix][F[:, 0]]), axis=1); F, MI = F[area > 1e-10], MI[area > 1e-10]
    V, Nn, Uu = P[ix], N[ix], U[ix]; R = RES[c.name]
    at = xatlas.Atlas(); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), Nn.astype(np.float32)); co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 1; co.normal_deviation_weight = 2.0; co.normal_seam_weight = 1.0; po.resolution = R; po.padding = 3; po.bilinear = True; po.create_image = False
    d = None
    for tries in range(12):                                                    # as many texels per meter as still fit on one page
        po.texels_per_unit = d or 0.0
        if tries == 0: at.generate(co, po)
        else: at = xatlas.Atlas(); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), Nn.astype(np.float32)); at.generate(co, po)
        if at.atlas_count == 1 and max(at.width, at.height) <= R: break
        d = (d or at.texels_per_unit) * .94
    vm, fi, lu = at[0]; lu = lu * [at.width / R, at.height / R] if at.width != R or at.height != R else lu
    print(f"{c.name}: {len(F)} triangles, {len(vm)} vertices, {at.chart_count} charts, {at.texels_per_unit:.0f} texels/m, pages {at.atlas_count}, fill {at.utilization:.2f}, {time.time() - t0:.0f} s", flush=True)
    V, Nn, Uu = V[vm], Nn[vm], Uu[vm]; me = bpy.data.meshes.new("Room " + c.name); me.from_pydata(V.tolist(), [], fi.tolist()); me.polygons.foreach_set("material_index", MI); me.polygons.foreach_set("use_smooth", [True] * len(fi))
    for n in names: me.materials.append(bpy.data.materials[n])
    for nm, u in (("UVMap", Uu), ("Light", lu)): l = me.uv_layers.new(name=nm); l.data.foreach_set("uv", u[fi.ravel()].ravel().astype(np.float32))
    me.normals_split_custom_set_from_vertices(Nn.tolist()); me.update(); o = bpy.data.objects.new("Room " + c.name, me); bpy.context.scene.collection.objects.link(o); rooms[c.name] = o; me.uv_layers["UVMap"].active_render = True; me.uv_layers.active = me.uv_layers["Light"]
    for q in obs: bpy.data.objects.remove(q)
glass = [o for o in bpy.data.objects if o.name.startswith("Glass")]
bpy.ops.wm.save_as_mainfile(filepath=OUT + "/baked.blend")

if not bpy.data.lights: light.lights()
light.settings(SPP); s = bpy.context.scene; s.cycles.use_adaptive_sampling = False; s.cycles.sample_clamp_indirect = 8; s.render.bake.margin = 6; s.render.bake.margin_type = "EXTEND"; s.render.bake.use_selected_to_active = False
nodes = {}
for m in bpy.data.materials:
    if m.use_nodes: n = m.node_tree.nodes.new("ShaderNodeTexImage"); m.node_tree.nodes.active = n; n.select = True; nodes[m.name] = n
s.render.image_settings.file_format = "OPEN_EXR"; s.render.image_settings.color_depth = "16"
for r, o in rooms.items():
    if only and r not in only: continue
    im = bpy.data.images.new("light_" + r, RES[r], RES[r], float_buffer=True, alpha=False); im.colorspace_settings.name = "Non-Color"
    for n in nodes.values(): n.image = im
    for q in bpy.data.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, use_clear=True, margin=6); im.filepath_raw = f"{OUT}/light_{r}.exr"; im.file_format = "OPEN_EXR"; im.save(); bpy.data.images.remove(im); print("baked", r, f"{time.time() - t0:.0f} s", flush=True)
# reflections: a panorama from the middle of each room
light.settings(192); cd = bpy.data.cameras.new("Probe"); cam = bpy.data.objects.new("Probe", cd); s.collection.objects.link(cam); s.camera = cam; cd.type = "PANO"; cd.panorama_type = "EQUIRECTANGULAR"; cam.rotation_euler = (np.pi / 2, 0, 0); s.render.resolution_x, s.render.resolution_y = 1024, 512; s.render.image_settings.file_format = "OPEN_EXR"
for r, p in PROBE.items():
    if only and r not in only: continue
    cam.location = p; s.render.filepath = f"{OUT}/probe_{r}.exr"; bpy.ops.render.render(write_still=True)
print("probes", f"{time.time() - t0:.0f} s", flush=True)

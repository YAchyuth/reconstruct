"""Render from the same spots as the photos.  blender -b home.blend --python render.py -- OUT WIDTH SAMPLES EXPOSURE photo photo ..."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import bpy, numpy as np
from mathutils import Matrix
import light
a = sys.argv[sys.argv.index("--") + 1:]; out, W, S, E = a[0], int(a[1]), int(a[2]), float(a[3]); os.makedirs(out, exist_ok=True)
z = np.load(HERE + "/cameras.npz"); K = z["K"]; w, h = z["wh"]
if not bpy.data.lights: light.lights()
light.settings(S, exposure=E); s = bpy.context.scene; s.render.resolution_x, s.render.resolution_y = W, int(round(W * h / w)); s.render.image_settings.file_format = "PNG"
cd = bpy.data.cameras.new("Photo"); cam = bpy.data.objects.new("Photo", cd); s.collection.objects.link(cam); s.camera = cam; cd.sensor_width = 36; cd.lens = K[0, 0] / w * 36; cd.clip_start = .03; cd.shift_x = (w / 2 - K[0, 2]) / w; cd.shift_y = (K[1, 2] - h / 2) / w
for i in a[4:]:
    c = z["c2w"][int(i)] @ np.diag([1, -1, -1, 1]); cam.matrix_world = Matrix(c.tolist()); s.render.filepath = f"{out}/{int(i):03d}.png"; bpy.ops.render.render(write_still=True)

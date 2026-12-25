"""Build the apartment.  blender -b --python scene.py -- [out.blend]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]; sys.path.append(HERE + "/pylib")
import bpy
import numpy as np
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
import shell
NOBASE = [(3.0, 1.0, 3.62, 1.50), (-5.96, .7, -2.7, 1.62), (-8.4, -1.25, -5.85, 1.6), (2.75, -.2, 3.54, -.1), (1.24, 4.25, 2.15, 4.4), (3.07, 1.61, 3.2, 2.46), (-1.6, 1.80, -1.48, 2.89), (-1.34, 2.98, -.41, 3.1),
          (3.75, 5.65, 3.84, 6.45), (3.75, 6.65, 3.84, 7.39), (6.07, 3.05, 7.01, 3.17), (-1.08, -3.7, -1.0, -2.6), (8.6, -2.33, 8.7, .33), (4.85, -3.9, 7.36, -3.78), (.55, -3.75, 3.1, -3.4), (8.7, 3.0, 8.75, 4.88), (-5.35, -3.75, -3.83, -3.4), (-2.7, -3.75, -1.1, -3.7)]
shell.build(NOBASE)
import furniture
furniture.build()
import light
light.lights(); light.settings(256, exposure=-.3)

# cameras at the spots where the real photos were taken
z = np.load(HERE + "/cameras.npz"); K, (w, h) = z["K"], z["wh"]; sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = 1114, 634
for name, i in (("Hall", 310), ("Hall 2", 160), ("Living room", 240), ("Living room 2", 340), ("Living room 3", 330), ("Study", 15), ("Study 2", 20), ("Bedroom", 550), ("Bedroom 2", 440), ("Piano room", 890), ("Piano", 955), ("Kitchen", 620), ("Kitchen 2", 710), ("Corridor", 600), ("Dining area", 730)):
    c = bpy.data.cameras.new(name); c.sensor_width = 36; c.lens = K[0, 0] / w * 36; c.clip_start = .03; o = bpy.data.objects.new("Camera " + name, c); o.matrix_world = Matrix((z["c2w"][i] @ np.diag([1, -1, -1, 1])).tolist()); sc.collection.objects.link(o)
    if name == "Living room": sc.camera = o
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
print("objects", len(bpy.data.objects), "triangles", sum(len(p.vertices) - 2 for o in bpy.data.objects if o.type == "MESH" for p in o.data.polygons))
bpy.ops.file.pack_all()
for im in bpy.data.images: im.filepath = im.filepath_raw = "//" + os.path.basename(im.filepath)          # keep machine paths out of the file
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a[0]) if a else HERE + "/home.blend", compress=True)

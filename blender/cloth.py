"""Drape the bed covers with a cloth simulation and save the result.  blender -b --python cloth.py"""
import os
import bpy, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def drape(name, size, start, boxes, floor=True, n=(130, 130), frames=90, seed=0, pin=False):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.frame_end = frames
    for a, b in boxes + ([((-4, -4, -.2), (4, 4, 0))] if floor else []):
        a, b = np.array(a), np.array(b); bpy.ops.mesh.primitive_cube_add(size=1, location=(a + b) / 2); o = bpy.context.object; o.scale = b - a; bpy.ops.object.transform_apply(scale=True)
        if a[2] > -.1: m = o.modifiers.new("b", "BEVEL"); m.width = .05; m.segments = 4; bpy.ops.object.modifier_apply(modifier="b")
        o.modifiers.new("c", "COLLISION"); o.collision.thickness_outer = .008; o.collision.cloth_friction = 12
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=n[0], y_subdivisions=n[1], size=1, location=start); o = bpy.context.object; o.scale = (*size, 1); bpy.ops.object.transform_apply(scale=True)
    r = np.random.default_rng(seed); v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); uv = v[:, :2].copy()
    w = sum(np.sin(v[:, 0] * r.uniform(2, 9) + v[:, 1] * r.uniform(2, 9) + r.uniform(0, 6)) for _ in range(6)); v[:, 2] += .022 * w; o.data.vertices.foreach_set("co", v.ravel()); o.data.update()
    m = o.modifiers.new("cloth", "CLOTH"); c = m.settings; c.quality = 10; c.mass = .35; c.tension_stiffness = c.compression_stiffness = 18; c.shear_stiffness = 6; c.bending_stiffness = .04; c.air_damping = 1.5
    if pin: g = o.vertex_groups.new(name="pin"); g.add([int(i) for i in np.nonzero((uv[:, 1] > uv[:, 1].max() - .02) & (abs(uv[:, 0]) < .70))[0]], 1.0, "REPLACE"); c.vertex_group_mass = "pin"
    m.collision_settings.collision_quality = 4; m.collision_settings.distance_min = .006; m.collision_settings.use_self_collision = True; m.collision_settings.self_distance_min = .006; m.point_cache.frame_end = frames
    for f in range(1, frames + 1): s.frame_set(f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); V = np.empty(len(e.vertices) * 3); e.vertices.foreach_get("co", V); V = V.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]; F = np.array([p.vertices[:] for p in e.polygons])
    np.savez(f"{HERE}/{name}.npz", v=V, f=F, uv=uv); print(name, V.min(0), V.max(0))


# double bed: cover hangs over both sides and the foot (foot at -y), pillows stay clear
drape("cover_bed", (2.30, 1.98), (0, -.42, .66), [((-.765, -1.015, .30), (.765, 1.015, .62)), ((-.81, -1.045, .01), (.81, 1.06, .29))], seed=1, pin=True)
# low mattress in the piano room
drape("cover_low", (1.95, 2.30), (0, 0, .42), [((-.74, -.98, .02), (.74, .98, .25))], seed=5)

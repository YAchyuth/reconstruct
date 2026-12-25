"""Daylight through the windows plus the ceiling lights, and render settings."""
import math
import bpy
from mathutils import Vector


def lights(sky=14.5, sun=17.0, lamps=1.0, fill=1.0):
    window_fill(fill)
    w = bpy.data.worlds.new("Sky"); bpy.context.scene.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]
    # bright overcast sky, a touch bluer overhead; the ground below is dimmer
    g = nt.nodes.new("ShaderNodeTexCoord"); s = nt.nodes.new("ShaderNodeSeparateXYZ"); r = nt.nodes.new("ShaderNodeValToRGB"); m = nt.nodes.new("ShaderNodeMapRange")
    m.inputs[1].default_value, m.inputs[2].default_value = -1, 1
    nt.links.new(g.outputs["Generated"], s.inputs[0]); nt.links.new(s.outputs["Z"], m.inputs[0]); nt.links.new(m.outputs[0], r.inputs[0]); nt.links.new(r.outputs[0], bg.inputs[0])
    e = r.color_ramp.elements; e[0].position, e[0].color = .40, (.30, .32, .33, 1); e[1].position, e[1].color = .52, (.80, .90, 1.0, 1); k = e.new(1.0); k.color = (.62, .78, 1.0, 1)
    bg.inputs[1].default_value = sky
    d = bpy.data.lights.new("Sun", "SUN"); d.energy = sun; d.angle = math.radians(.7); d.color = (1, .98, .95); o = bpy.data.objects.new("Sun", d); o.rotation_euler = Vector((-.62, -.20, -.76)).to_track_quat("-Z", "Y").to_euler(); bpy.context.scene.collection.objects.link(o)
    for n, x, y, z, p in (("Hall", 1.55, 2.25, 2.66, 60), ("Hall 2", 1.6, .5, 2.7, 18), ("Entry", -.97, 2.36, 2.70, 26), ("Corridor 1", -1.8, .6, 2.80, 22), ("Corridor 2", -3.3, .6, 2.80, 22), ("Corridor 3", -4.9, .6, 2.80, 22), ("Kitchen 1", -7.3, .35, 2.80, 20), ("Kitchen 2", -6.4, .35, 2.80, 20), ("Kitchen 3", -7.3, -.95, 2.80, 16), ("Kitchen 4", -6.2, -.95, 2.80, 16)):
        l = bpy.data.lights.new(n, "POINT" if n in ("Hall", "Entry") else "AREA"); l.energy = p * lamps; l.color = (1, .97, .92)
        if l.type == "AREA": l.shape, l.size = "DISK", .11
        else: l.shadow_soft_size = .06
        q = bpy.data.objects.new(n, l); q.location = (x, y, z); q.visible_camera = False; q.visible_glossy = False; bpy.context.scene.collection.objects.link(q)


def window_fill(k=1.0):
    """Extra soft daylight for the rooms whose shades are half down."""
    for n, loc, rot, sx, sy, p in (("Bedroom", (8.60, 3.95, 1.30), (0, 90, 0), 1.3, 1.5, 120), ("Piano room", (-1.90, -3.66, 1.55), (-90, 0, 0), 1.2, 1.5, 60), ("Study", (1.8, -3.60, 1.7), (-90, 0, 0), 2.0, 1.6, 40), ("Dining", (-4.6, -3.60, 1.7), (-90, 0, 0), 1.1, 1.6, 40)):
        l = bpy.data.lights.new("Fill " + n, "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y, l.energy, l.color = sx, sy, p * k, (.82, .91, 1); o = bpy.data.objects.new("Fill " + n, l); o.location = loc; o.rotation_euler = [math.radians(a) for a in rot]; o.visible_camera = o.visible_glossy = False; bpy.context.scene.collection.objects.link(o)


def settings(samples=128, gpu=True, exposure=0.0):
    s = bpy.context.scene; s.render.engine = "CYCLES"; c = s.cycles; c.samples = samples; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.max_bounces = 10; c.diffuse_bounces = 8; c.glossy_bounces = 4; c.transparent_max_bounces = 16; c.sample_clamp_indirect = 6; c.caustics_reflective = c.caustics_refractive = False; c.use_adaptive_sampling = True; c.adaptive_threshold = .02
    s.view_settings.view_transform = "Khronos PBR Neutral"; s.view_settings.exposure = exposure
    if gpu:
        p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
        for d in p.devices: d.use = d.type == "OPTIX"
        c.device = "GPU"; s.render.use_persistent_data = True

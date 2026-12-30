#!/usr/bin/env python3
"""Assemble avatar + outfit + one upper garment in Blender and render turntable frames. render-python (bpy), Cycles.

The subject turns, camera, lights and backdrop stay: the same as a camera orbiting clockwise (seen from above) with its studio.
Frame angle a: 0 = front, 90 = subject's right side, 180 = back, 270 = subject's left side.
Film is transparent with a shadow catcher; frames are composited over a plate made from the photo's own backdrop.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = (720, 1280)
SHADOW = 0.62                                              # the photo's ground shadow is fainter than a floor of our albedo gives
CAM = dict(dist=5.2, height=1.02, fill=0.82)
LOOK = dict(exposure=0.0, key=95.0, fill=26.0, rim=22.0, amb=0.62, hair_amount=1.0)
GAIN = {k: [1.0, 1.0, 1.0] for k in ("head", "body", "skirt", "socks", "shoe", "hair", "garment")}


def set_enum(o, p, wanted):
    for w in wanted:
        try:
            setattr(o, p, w)
            return w
        except TypeError:
            continue
    raise SystemExit(f"none of {wanted} for {p}")


class Mat:
    """Principled material with a few helpers."""

    def __init__(self, name, **kw):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()
        self.b, self.o = self.n("BsdfPrincipled"), self.n("OutputMaterial")
        self.l(self.b.outputs[0], self.o.inputs["Surface"])
        for k, v in kw.items():
            self.b.inputs[k.replace("_", " ")].default_value = v

    def n(self, k):
        return self.t.nodes.new("ShaderNode" + k)

    def l(self, a, b):
        self.t.links.new(a, b)

    def uv(self, scale=None):
        u = self.n("UVMap")
        u.uv_map = "UVMap"
        if scale is None:
            return u.outputs[0]
        m = self.n("Mapping")
        m.inputs["Scale"].default_value = scale
        self.l(u.outputs[0], m.inputs["Vector"])
        return m.outputs[0]

    def image(self, path, data=False, vec=None):
        n = self.n("TexImage")
        n.image = bpy.data.images.load(path, check_existing=True)
        n.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        n.interpolation = "Cubic"
        self.l(vec if vec is not None else self.uv(), n.inputs["Vector"])
        return n.outputs["Color"]

    def noise(self, scale, detail=3.0, vec=None, rough=0.5):
        n = self.n("TexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        if vec is None:
            c = self.n("TexCoord")
            vec = c.outputs["Object"]
        self.l(vec, n.inputs["Vector"])
        return n.outputs[0]

    def wave(self, scale, vec, axis="X"):
        n = self.n("TexWave")
        n.wave_type, n.bands_direction, n.wave_profile = "BANDS", axis, "SIN"
        n.inputs["Scale"].default_value = scale
        self.l(vec, n.inputs["Vector"])
        return n.outputs["Fac"]

    def math(self, op, a, b):
        n = self.n("Math")
        n.operation = op
        for i, x in enumerate((a, b)):
            if hasattr(x, "links"):
                self.l(x, n.inputs[i])
            else:
                n.inputs[i].default_value = x
        return n.outputs[0]

    def mul(self, col, gain):
        """Colour times an RGB gain."""
        n = self.n("Mix")
        n.data_type, n.blend_type, n.clamp_result = "RGBA", "MULTIPLY", False
        n.inputs[0].default_value = 1.0
        a, b = [s for s in n.inputs if s.type == "RGBA"]
        self.l(col, a) if hasattr(col, "links") else setattr(a, "default_value", (*col, 1))
        b.default_value = (*gain, 1)
        return next(s for s in n.outputs if s.type == "RGBA")

    def tint(self, col, fac, amount):
        """Colour scaled by 1 + amount * (fac - 0.5)."""
        g = self.math("ADD", self.math("MULTIPLY", self.math("SUBTRACT", fac, 0.5), amount), 1.0)
        c = self.n("VectorMath")
        c.operation = "SCALE"
        self.l(col, c.inputs[0]) if hasattr(col, "links") else setattr(c.inputs[0], "default_value", col)
        self.l(g, c.inputs["Scale"])
        return c.outputs[0]

    def bump(self, h, dist, strength=1.0):
        n = self.n("Bump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.l(h, n.inputs["Height"])
        self.l(n.outputs[0], self.b.inputs["Normal"])

    def color(self, c):
        self.l(c, self.b.inputs["Base Color"])


def mesh(name, v, q, uv=None, mats=(), mi=None, parent=None, sub=0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v, float).tolist(), [], np.asarray(q).tolist())
    if uv is not None:
        me.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.asarray(uv, np.float32).ravel())
    for m in mats:
        me.materials.append(m.m if isinstance(m, Mat) else m)
    if mi is not None:
        me.polygons.foreach_set("material_index", np.asarray(mi, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.validate()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    if sub:
        s = o.modifiers.new("sub", "SUBSURF")
        s.levels = s.render_levels = sub
    return o


def avatar(d, root, hide):
    b = np.load(f"{d}/body.npz")
    import glob
    z = np.load(sorted(glob.glob(os.environ["HF_HOME"] + "/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_body.npz"))[-1])
    G = {str(n): z["vertex_groups"][i] > 0.5 for i, n in enumerate(z["vertex_group_names"])}
    q, uv, v = b["quads"], b["uv"].copy(), b["v"]
    face = lambda g: G[g][q].all(1)
    head = face("head") & face("skin")
    uv[head] = (uv[head] - [0, 0.5]) * 2
    skin = dict(Subsurface_Weight=0.22, Subsurface_Radius=(1.0, 0.35, 0.2), Subsurface_Scale=0.006, Roughness=0.52, Specular_IOR_Level=0.35, Sheen_Weight=0.08, Sheen_Roughness=0.5)
    mats = []
    for n, k in (("head", "head"), ("body", "body")):
        m = Mat(f"skin_{n}", **skin)
        m.color(m.mul(m.image(f"{d}/{n}_albedo.png"), GAIN[k]))
        m.bump(m.noise(1400.0, 2.0), 0.00012, 0.35)
        mats.append(m)
    mats += [Mat("sclera", Base_Color=(0.40, 0.36, 0.34, 1), Roughness=0.3, Subsurface_Weight=0.2, Subsurface_Scale=0.003),
             Mat("iris", Base_Color=(0.018, 0.008, 0.004, 1), Roughness=0.4, Specular_IOR_Level=0.1),
             Mat("pupil", Base_Color=(0.002, 0.002, 0.002, 1), Roughness=0.4, Specular_IOR_Level=0.1),
             Mat("mouth", Base_Color=(0.25, 0.07, 0.06, 1), Roughness=0.5)]
    c = Mat("cornea", Base_Color=(1, 1, 1, 1), Transmission_Weight=1.0, Roughness=0.02, IOR=1.18)
    lp, mx, tr, mix = c.n("LightPath"), c.n("Math"), c.n("BsdfTransparent"), c.n("MixShader")
    mx.operation = "MAXIMUM"
    c.l(lp.outputs["Is Shadow Ray"], mx.inputs[0]), c.l(lp.outputs["Is Diffuse Ray"], mx.inputs[1])
    c.l(mx.outputs[0], mix.inputs[0]), c.l(c.b.outputs[0], mix.inputs[1]), c.l(tr.outputs[0], mix.inputs[2]), c.l(mix.outputs[0], c.o.inputs["Surface"])
    mats.append(c)
    mi = np.where(head, 0, 1)
    for g, i in (("mouth_sock", 5), ("tongue", 5), ("gums", 5), ("teeth", 5), ("eyes", 2), ("scleras", 2), ("irises", 3), ("pupils", 4), ("eye_exteriors", 6)):
        mi[face(g)] = i
    keep = ~hide[q].all(1)
    return mesh("gnm_avatar", v, q[keep], uv[keep], mats, mi[keep], root, sub=1)


def outfit(d, root):
    z = np.load(f"{d}/outfit.npz")
    get = lambda n: (z[n + "_v"], z[n + "_q"], z[n + "_uv"])
    yellow = Mat("skirt_cotton", Roughness=0.82, Sheen_Weight=0.10, Sheen_Roughness=0.5, Specular_IOR_Level=0.25)
    c = yellow.tint((0.86, 0.72, 0.43), yellow.noise(9.0, 4.0), 0.07)
    c = yellow.tint(c, yellow.noise(160.0, 3.0, rough=0.7), 0.10)
    yellow.color(yellow.mul(c, GAIN["skirt"]))
    u = yellow.uv()
    w = yellow.math("ADD", yellow.wave(420.0, u, "X"), yellow.wave(420.0, u, "Y"))
    yellow.bump(yellow.math("ADD", yellow.math("MULTIPLY", w, 0.12), yellow.math("MULTIPLY", yellow.noise(28.0, 4.0), 2.0)), 0.0012, 0.6)
    o = mesh("skirt", *get("skirt")[:2], get("skirt")[2], [yellow], parent=root)
    s = o.modifiers.new("thick", "SOLIDIFY")
    s.thickness, s.offset = 0.0011, -1.0
    white = Mat("sock_cotton", Roughness=0.88, Sheen_Weight=0.12, Specular_IOR_Level=0.2)
    white.color(white.mul(white.tint((0.80, 0.79, 0.77), white.noise(300.0), 0.05), GAIN["socks"]))
    white.bump(white.math("ADD", white.wave(10.0, white.uv((1.0, 1.0, 1.0)), "X"), white.math("MULTIPLY", white.noise(900.0), 0.3)), 0.0011, 0.9)
    mesh("socks", *get("socks")[:2], get("socks")[2], [white], parent=root, sub=1)
    lea = Mat("shoe_leather", Roughness=0.48, Specular_IOR_Level=0.4)
    lea.color(lea.mul((0.80, 0.79, 0.765), GAIN["shoe"]))
    lea.bump(lea.noise(420.0, 3.0), 0.0003, 0.4)
    rub = Mat("shoe_rubber", Roughness=0.6, Specular_IOR_Level=0.35)
    rub.color(rub.mul((0.74, 0.72, 0.68), GAIN["shoe"]))
    lace = Mat("shoe_lace", Roughness=0.85)
    lace.color(lace.mul((0.78, 0.76, 0.70), GAIN["shoe"]))
    lace.bump(lace.wave(150.0, lace.uv(), "Y"), 0.0003, 0.5)
    mesh("shoe_upper", *get("shoe_upper")[:2], get("shoe_upper")[2], [lea], parent=root, sub=1)
    mesh("shoe_sole", *get("shoe_sole")[:2], get("shoe_sole")[2], [rub], parent=root)
    mesh("shoe_outsole", *get("shoe_outsole")[:2], get("shoe_outsole")[2], [rub], parent=root)
    mesh("laces", *get("laces")[:2], get("laces")[2], [lace], parent=root)


def hair(d, root):
    z = np.load(f"{d}/hair.npz")
    P = z["P"]
    n, k = P.shape[:2]
    cu = bpy.data.hair_curves.new("hair")
    cu.add_curves([k] * n)
    cu.attributes["position"].data.foreach_set("vector", P.ravel())
    s = np.linspace(0, 1, k, dtype=np.float32)
    r = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", (z["radius"][:, None] * np.interp(s, [0, 0.5, 0.85, 1], [1, 0.95, 0.65, 0.3])[None]).astype(np.float32).ravel())
    # Absorption = inverse of Cycles' multiple-scattering colour, raised because one or two bounces dominate under a key light.
    ramp = np.stack([np.interp(s, [0, 0.30, 1], z["col"][:, c]) for c in range(3)], 1) * np.array(GAIN["hair"])
    b = 0.36
    kk = ((((0.245 * b + 5.574) * b - 10.73) * b + 2.532) * b - 0.215) * b + 5.969
    sig = LOOK["hair_amount"] * (np.log(np.clip(ramp, 1e-4, 0.99)) / kk) ** 2
    a = cu.attributes.new("sigma", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", (sig[None] / z["tone"][:, None, None]).astype(np.float32).ravel())
    m = Mat("hair_principled")
    h, at, inf = m.n("BsdfHairPrincipled"), m.n("Attribute"), m.n("HairInfo")
    h.model, h.parametrization = "CHIANG", "ABSORPTION"
    at.attribute_name = "sigma"
    m.l(at.outputs["Vector"], h.inputs["Absorption Coefficient"])
    m.l(inf.outputs["Random"], h.inputs["Random"])
    for key, v in (("Roughness", 0.30), ("Radial Roughness", b), ("Coat", 0.05), ("Random Roughness", 0.15)):
        h.inputs[key].default_value = v
    m.l(h.outputs[0], m.o.inputs["Surface"])
    cu.materials.append(m.m)
    o = bpy.data.objects.new("hair", cu)
    bpy.context.scene.collection.objects.link(o)
    o.parent = root
    bpy.context.scene.cycles_curves.shape = "THICK"


def garment(g, root):
    z = np.load(f"{g}/garment.npz")
    p = json.load(open(f"{g}/garment.json"))["material"]
    m = Mat("garment_cloth", Roughness=p["roughness"], Sheen_Weight=p["sheen"], Sheen_Roughness=0.45, Specular_IOR_Level=0.2)
    m.color(m.mul(m.image(f"{g}/albedo.png"), GAIN["garment"]))
    h = m.image(f"{g}/height.png", data=True)
    m.bump(h, p["bump_m"], 1.0)
    o = mesh("garment", z["v"], z["quads"], z["uv"], [m], parent=root)
    s = o.modifiers.new("thick", "SOLIDIFY")
    s.thickness, s.offset, s.use_even_offset = p["thickness_m"], 1.0, False
    s = o.modifiers.new("sub", "SUBSURF")
    s.levels = s.render_levels = 1
    if "btn_v" in z:
        k = Mat("buttons", Roughness=0.38, Specular_IOR_Level=0.5)
        k.color(k.mul((0.013, 0.007, 0.006), (1, 1, 1)))
        mesh("buttons", z["btn_v"], z["btn_q"], None, [k], parent=root)
    return z["hide"] if "hide" in z else None


def studio(device, samples):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c = s.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if device == "GPU":
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for x in prefs.devices:
            x.use = x.type == "CUDA"
        if not any(x.use for x in prefs.devices):
            raise SystemExit("no CUDA device")
    else:
        prefs.compute_device_type = "NONE"
        s.render.threads_mode, s.render.threads = "FIXED", int(os.environ.get("T3_THREADS", "16"))
    c.device = device
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.seed = samples, True, 0.015, 0
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.max_bounces, c.transparent_max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 10, 24, 4, 6, 8
    c.sample_clamp_indirect = 4.0
    r = s.render
    r.use_persistent_data = True
    r.resolution_percentage = 100
    r.film_transparent, r.use_compositing, r.use_sequencer = True, False, False
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGBA", "8"
    r.filter_size = 1.3
    vs = s.view_settings
    s.display_settings.display_device = "sRGB"
    view = set_enum(vs, "view_transform", ["ACES 2.0", "ACES 1.3", "AgX"])
    vs.look, vs.exposure, vs.gamma = "None", LOOK["exposure"], 1.0
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (1.0, 0.985, 0.965, 1), LOOK["amb"]
    tgt = Vector((0, 0, 0.95))

    def area(name, az, el, dist, size, power, col=(1, 0.985, 0.965)):
        l = bpy.data.lights.new(name, "AREA")
        l.shape, l.size, l.energy, l.color = "DISK", size, power, col
        o = bpy.data.objects.new(name, l)
        s.collection.objects.link(o)
        a, e = math.radians(az), math.radians(el)
        p = tgt + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
        o.matrix_world = Matrix.Translation(p) @ (p - tgt).to_track_quat("Z", "Y").to_matrix().to_4x4()
        o.visible_camera = False
    area("key", -38, 42, 3.4, 1.5, LOOK["key"])               # from camera left, as the photo's shadow falls to the right
    area("fill", 42, 18, 3.6, 2.2, LOOK["fill"])
    area("rim", 150, 45, 3.2, 1.2, LOOK["rim"])
    fl = mesh("floor", [(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], [(0, 1, 2, 3)])
    fm = Mat("floor", Base_Color=(0.55, 0.53, 0.50, 1), Roughness=0.9)
    fl.data.materials.append(fm.m)
    fl.is_shadow_catcher = True
    return view


def camera(crown):
    s = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    H = crown / CAM["fill"]                                   # metres shown by the frame height at the subject
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle = 2 * math.atan(H / 2 / CAM["dist"])
    cam.location = (0, -CAM["dist"], CAM["height"])
    cam.rotation_euler = (math.pi / 2, 0, 0)
    cam.data.shift_y = (crown / 2 - CAM["height"]) / H * 1.0
    cam.data.clip_start = 0.05
    s.render.resolution_x, s.render.resolution_y = SIZE
    return cam


def build(d, g):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root = bpy.data.objects.new("turntable", None)
    bpy.context.scene.collection.objects.link(root)
    b = np.load(f"{d}/body.npz")
    zb = b["v"][:, 2]
    names = [str(x) for x in b["joint_names"]]
    leg = np.isin(b["dom"], [i for i, n in enumerate(names) if any(k in n for k in ("knee", "foot", "toe"))])
    feet = leg & (zb < (1180 - 1042) * float(b["px_m"]))      # inside socks and shoes
    trunk = np.isin(b["dom"], [i for i, n in enumerate(names) if any(k in n for k in ("hips", "spine", "leg"))])
    hide = (trunk & (zb < 1.22)) if not g else np.zeros(len(zb), bool)   # never show an undressed torso
    if g:
        h = garment(g, root)
        hide = h if h is not None else hide
    hide = hide | feet
    avatar(d, root, hide)
    outfit(d, root)
    hair(d, root)
    return root, float(np.load(f"{d}/hair.npz")["P"][..., 2].max())


def composite(rgba, plate, out):
    a = rgba[..., 3:].astype(np.float32) / 255
    a = np.where((rgba[..., :3].max(-1, keepdims=True) < 3) & (a < 0.97), a * SHADOW, a)      # shadow catcher only
    x = rgba[..., :3].astype(np.float32) * a + plate * (1 - a)
    Image.fromarray(np.clip(x + 0.5, 0, 255).astype(np.uint8)).save(out, optimize=False, compress_level=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--garment")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plate", required=True)
    ap.add_argument("--angles", default="all", help="'all' = 36 canonical frames, or comma separated degrees")
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--zoom", help="x0,y0,x1,y1 in 0..1 of the frame: render only this window, magnified by --mag")
    ap.add_argument("--mag", type=float, default=1.0)
    ap.add_argument("--save-blend")
    a = ap.parse_args()
    t0 = time.time()
    cal = f"{a.dir}/calibrate.json"
    if os.path.exists(cal):
        c = json.load(open(cal))
        GAIN.update(c.get("gain", {})), LOOK.update(c.get("look", {}))
    if a.garment and os.path.exists(f"{a.garment}/gain.json"):
        GAIN["garment"] = json.load(open(f"{a.garment}/gain.json"))
    root, crown = build(a.dir, a.garment)
    view = studio(a.device, a.samples)
    camera(crown)
    s = bpy.context.scene
    os.makedirs(a.out, exist_ok=True)
    plate = np.asarray(Image.open(a.plate).convert("RGB")).astype(np.float32)
    s.render.resolution_x, s.render.resolution_y = [round(v * a.mag) for v in SIZE]
    if a.zoom:
        x0, y0, x1, y1 = [float(v) for v in a.zoom.split(",")]
        r = s.render
        r.use_border, r.use_crop_to_border = True, True
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x1, 1 - y1, 1 - y0
    if a.save_blend:
        for im in bpy.data.images:
            if im.source == "FILE" and not im.packed_file:
                im.pack()
        bpy.ops.wm.save_as_mainfile(filepath=a.save_blend, compress=True)
    t_load, per = time.time() - t0, []
    todo = [(i, i * 10.0) for i in range(36)] if a.angles == "all" else [(round(float(x)), float(x)) for x in a.angles.split(",")]
    tmp = f"{a.out}/_rgba.png"
    for i, deg in todo:
        t = time.time()
        root.rotation_euler = (0, 0, math.radians(deg))
        s.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        im = np.asarray(Image.open(tmp))
        p = plate
        if im.shape[:2] != plate.shape[:2]:
            full = Image.fromarray(plate.astype(np.uint8)).resize([round(v * a.mag) for v in SIZE], Image.BICUBIC)
            if a.zoom:
                l, u = round(x0 * full.width), round(y0 * full.height)
                full = full.crop((l, u, l + im.shape[1], u + im.shape[0]))
            p = np.asarray(full).astype(np.float32)
        composite(im, p, f"{a.out}/frame_{i:03d}.png")
        per.append(round(time.time() - t, 2))
    os.remove(tmp)
    info = {"view_transform": view, "device": a.device, "samples": a.samples, "look": LOOK, "gain": GAIN, "scene_build_sec": round(t_load, 2), "frame_sec": per, "total_sec": round(time.time() - t0, 2), "bpy": bpy.app.version_string}
    json.dump(info, open(f"{a.out}/render_info.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("view_transform", "scene_build_sec", "total_sec")}), "first/median frame", per[0], float(np.median(per)))


if __name__ == "__main__":
    main()

"""Spring, studio subject. Reproducible, metric, hand-animated on 30fps live-action track."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

if "--" not in sys.argv:
    raise ValueError("Pass a prepared shot folder and a mode after --")
A = sys.argv[sys.argv.index("--") + 1 :]
D = Path(A[0]).expanduser().resolve()
import hashlib

signature = hashlib.sha256((D / "capture.json").read_bytes() + Path(__file__).read_bytes()).hexdigest()
data = json.loads((D / "capture.json").read_text(encoding="utf-8"))
F = data["f"]
MODEL_F = data["model_f"]
scale0 = float(data["scale"])
entry = data["show_frame"]
beats = data.get("motion", list(range(283)))
assert 0 <= entry < data["land"] and len(data["camera"]) == len(data["twig"]) == len(beats) == 283

Cref = np.array(data["base"][:3])
Rref = np.array(data["base"][3:]).reshape(3, 3)


def unproject(x, y, z):
    ray = Rref @ np.array([(x - 480) / MODEL_F, (270 - y) / MODEL_F, -1.0])
    return Cref + (z - Cref[2]) / ray[2] * ray


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def sat(x):
    return np.maximum(0, np.minimum(x, 1))


def smooth(x):
    t = sat(x)
    return t * t * (3 - 2 * t)


def step(a, b, x):
    return smooth((x - a) / (b - a))


def mix(a, b, t):
    return a + (b - a) * t


def pt(x, y, z, r):
    return np.r_[unproject(x, y, z), r]


def mat4(k):
    r = Matrix(np.array(k[3:]).reshape(3, 3).tolist()).to_4x4()
    r.translation = Vector(k[:3])
    return r


def assign(t, k, v):
    try:
        t.inputs[k].default_value = v
    except (KeyError, TypeError, ValueError):
        pass


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.10
    sc.render.fps = 30
    sc.frame_start = 1
    sc.frame_end = 283
    sc.world = bpy.data.worlds.new("Studio sky · diffuse office")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.81, 0.86, 0.96, 1)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.235
    return sc


sc = reset()


def folder(label):
    c = bpy.data.collections.new(label)
    sc.collection.children.link(c)
    return c


woodcol = folder("01 · 褶皱、皮层和断面 / Old wood")
vegcol = folder("02 · 生长带 / Epiphytes")
stagecol = folder("03 · 实拍机位与柔光 / Plate match")
root = bpy.data.objects.new("枝条 · 手指随动与落纸", None)
woodcol.objects.link(root)
root.empty_display_size = 0.07


def shad(name, kind="bark", color=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    N = tree.nodes
    L = tree.links
    p = N.get("Principled BSDF")
    p.location = (540, 55)
    N["Material Output"].location = (1120, 40)

    def node(typ, x, y):
        n = N.new("ShaderNode" + typ)
        n.location = (x, y)
        return n

    def link(a, aa, b, bb):
        L.new(a.outputs[aa], b.inputs[bb])

    def mult(inp, j, x, y, op="MULTIPLY"):
        n = node("Math", x, y)
        n.operation = op
        n.inputs[1].default_value = j
        link(inp, 0, n, 0)
        return n

    if color is not None:
        assign(p, "Base Color", (*color, 1))
        assign(p, "Roughness", 0.77)
        assign(p, "Specular IOR Level", 0.22)
        return m
    att = node("Attribute", -1100, 200)
    att.attribute_name = "tint"
    coords = node("TexCoord", -1280, -260)

    def noise(src, idx, scale, detail, x, y, rough=0.63, dist=0.15):
        no = node("TexNoise", x, y)
        link(src, idx, no, "Vector")
        assign(no, "Scale", scale)
        assign(no, "Detail", detail)
        assign(no, "Roughness", rough)
        assign(no, "Distortion", dist)
        return no

    def mulColor(a, k, b, q, fac, x, y):
        n = node("MixRGB", x, y)
        n.blend_type = "MULTIPLY"
        n.inputs[0].default_value = fac
        link(a, k, n, 1)
        link(b, q, n, 2)
        return n

    def ramp(no, coords, x, y):
        n = node("ValToRGB", x, y)
        r = n.color_ramp
        r.elements.remove(r.elements[1])
        for idx, (loc, co) in enumerate(coords):
            b = r.elements.new(loc) if idx else r.elements[0]
            b.position = loc
            b.color = (*co, 1.0)
        link(no, "Fac", n, 0)
        return n

    if kind == "bark":
        axes = node("Attribute", -1275, -715)
        axes.attribute_name = "fibers"
        plate = noise(axes, "Vector", 1.7, 5.1, -1000, -720, 0.62, 0.37)
        cellular = node("TexVoronoi", -720, -675)
        cellular.feature = "DISTANCE_TO_EDGE"
        assign(cellular, "Scale", 2.7)
        assign(cellular, "Randomness", 0.91)
        warp = node("VectorMath", -820, -990)
        warp.operation = "SCALE"
        assign(warp, "Scale", 0.38)
        link(plate, "Color", warp, 0)
        add = node("VectorMath", -600, -958)
        add.operation = "ADD"
        link(axes, "Vector", add, 0)
        link(warp, 0, add, 1)
        link(add, 0, cellular, "Vector")
        cr = node("ValToRGB", -410, -705)
        link(cellular, "Distance", cr, "Fac")
        for i, (loc, t) in enumerate([(0.0, 0.29), (0.065, 1.0)]):
            cr.color_ramp.elements[i].position = loc
            cr.color_ramp.elements[i].color = (t, t, t, 1.0)
        grain = noise(coords, "Object", 125, 5.0, -999, -192, 0.66, 0.32)
        mottles = noise(coords, "Object", 20, 6.3, -978, 33, 0.79, 0.61)
        grey = ramp(
            mottles,
            [
                (0.25, (0.14, 0.105, 0.092)),
                (0.43, (0.36, 0.32, 0.307)),
                (0.50, (0.77, 0.743, 0.722)),
                (0.614, (1.18, 1.16, 1.13)),
                (0.71, (1.64, 1.74, 1.64)),
            ],
            -695,
            140,
        )
        surface = mulColor(att, "Color", grey, 0, 0.96, -350, 190)
        v = mulColor(surface, 0, cr, 0, 0.60, -105, 197)
        sp = ramp(
            grain,
            [
                (0.24, (0.18, 0.15, 0.1)),
                (0.455, (0.66, 0.63, 0.64)),
                (0.60, (1.18, 1.17, 1.12)),
                (0.779, (1.93, 1.76, 1.53)),
            ],
            -690,
            -166,
        )
        s = mulColor(v, 0, sp, 0, 0.94, 142, 170)
        link(s, 0, p, "Base Color")
        b = node("Bump", 13, -356)
        link(cr, 0, b, "Height")
        assign(b, "Distance", 0.0037)
        assign(b, "Strength", 0.47)
        b2 = node("Bump", 268, -179)
        link(b, "Normal", b2, "Normal")
        link(grain, "Fac", b2, "Height")
        assign(b2, "Strength", 0.48)
        assign(b2, "Distance", 0.0033)
        link(b2, "Normal", p, "Normal")
        assign(p, "Roughness", 0.73)
        assign(p, "Specular IOR Level", 0.29)
    elif kind in ("leaf", "fern", "moss"):
        rest = node("Attribute", -1080, -317)
        rest.attribute_name = "fibers"
        coarse = noise(rest, "Vector", 68, 3.4, -770, 10, 0.64, 0.1)
        grey = ramp(
            coarse,
            [(0.22, (0.38, 0.49, 0.38)), (0.47, (0.88, 0.96, 0.72)), (0.73, (1.45, 1.18, 0.97))],
            -518,
            9,
        )
        var = mulColor(att, "Color", grey, 0, 0.70, -235, 202)
        link(var, 0, p, "Base Color")
        assign(p, "Roughness", 0.49 if kind != "moss" else 0.86)
        assign(p, "Specular IOR Level", 0.31 if kind != "moss" else 0.22)
        if kind != "moss":
            micro = noise(rest, "Vector", 247, 2.6, -632, -356, 0.55, 0.1)
            b2 = node("Bump", 198, -195)
            link(micro, "Fac", b2, "Height")
            assign(b2, "Strength", 0.23)
            assign(b2, "Distance", 0.00053)
            link(b2, "Normal", p, "Normal")
            # Each lamina receives stable petiole-to-tip and edge coordinates.
            # The two banks of diagonal veins meet at the raised midrib.
            uv = node("Attribute", -1520, 830)
            uv.attribute_name = "blade"
            sp = node("SeparateXYZ", -1320, 845)
            link(uv, "Vector", sp, 0)

            def op(what, x, y, port1, k1, port2=None, k2=0, v=None):
                val = node("Math", x, y)
                val.operation = what
                link(port1, k1, val, 0)
                if port2 is not None:
                    link(port2, k2, val, 1)
                if v is not None:
                    val.inputs[1].default_value = v
                return val

            outer = op("ABSOLUTE", -1100, 710, sp, 1)
            band = op("MULTIPLY", -1100, 1010, sp, 0, v=6.5)
            branch = op("MULTIPLY", -924, 718, outer, 0, v=1.02)
            u = op("SUBTRACT", -742, 971, band, 0, branch, 0)
            vein = op("PINGPONG", -552, 898, u, 0, v=0.50)
            ridges = op("SUBTRACT", -365, 799, vein, 0, v=0.075)
            fine = op("MULTIPLY", -199, 780, ridges, 0, v=-10.5)
            fine.use_clamp = True
            rib = op("SUBTRACT", -518, 609, outer, 0, v=0.069)
            spine = op("MULTIPLY", -312, 593, rib, 0, v=-11.0)
            spine.use_clamp = True
            minor = op("MULTIPLY", -81, 740, fine, 0, v=0.19)
            mask = op("ADD", 91, 620, minor, 0, spine, 0)
            contrast = op("MULTIPLY", 195, 550, mask, 0, v=0.49)
            contrast.use_clamp = True
            lighten = node("MixRGB", 363, 447)
            lighten.blend_type = "MIX"
            link(contrast, 0, lighten, 0)
            link(var, 0, lighten, 1)
            lighten.inputs[2].default_value = (0.31, 0.35, 0.115, 1.0)
            link(lighten, 0, p, "Base Color")
            b3 = node("Bump", 377, -434)
            link(mask, 0, b3, "Height")
            assign(b3, "Strength", 0.31)
            assign(b3, "Distance", 0.00024)
            link(b2, "Normal", b3, "Normal")
            link(b3, "Normal", p, "Normal")
            tr = node("BsdfTranslucent", 490, 323)
            link(lighten, 0, tr, 0)
            comb = node("MixShader", 885, 104)
            comb.inputs[0].default_value = 0.294 if kind == "leaf" else 0.265
            link(p, 0, comb, 1)
            link(tr, 0, comb, 2)
            link(comb, 0, N["Material Output"], 0)
    else:
        grain = noise(coords, "Object", 196, 3.7, -666, 50, 0.75, 0.39)
        gray = ramp(
            grain,
            [
                (0.23, (0.18, 0.155, 0.12)),
                (0.44, (0.73, 0.65, 0.58)),
                (0.64, (1.14, 1.05, 0.94)),
                (0.77, (1.5, 1.45, 1.28)),
            ],
            -406,
            25,
        )
        s = mulColor(att, "Color", gray, 0, 0.9, 85, 185)
        link(s, 0, p, "Base Color")
        b = node("Bump", 162, -240)
        link(grain, "Fac", b, "Height")
        assign(b, "Distance", 0.0038)
        assign(b, "Strength", 0.48)
        link(b, "Normal", p, "Normal")
        assign(p, "Roughness", 0.85)
        assign(p, "Specular IOR Level", 0.19)
    return m


def mesh(name, vs, fs, mat, col=woodcol, colors=None, fibers=None, parent=True, smoothshade=True):
    vs = np.ascontiguousarray(vs, dtype=np.float32).reshape(-1, 3)
    fs = np.ascontiguousarray(fs, dtype=np.int32)
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(vs))
    m.vertices.foreach_set("co", vs.ravel())
    m.loops.add(fs.size)
    m.loops.foreach_set("vertex_index", fs.ravel())
    m.polygons.add(len(fs))
    m.polygons.foreach_set("loop_start", np.arange(0, fs.size, fs.shape[1], dtype=np.int32))
    m.update(calc_edges=True)
    if smoothshade:
        m.polygons.foreach_set("use_smooth", np.ones(len(fs), bool))
    if colors is not None:
        a = m.color_attributes.new(name="tint", type="FLOAT_COLOR", domain="POINT")
        clr = np.empty((len(vs), 4), np.float32)
        clr[:, :3] = np.asarray(colors).reshape(-1, 3)
        clr[:, 3] = 1.0
        a.data.foreach_set("color", clr.ravel())
    if fibers is not None:
        att = m.attributes.new("fibers", "FLOAT_VECTOR", "POINT")
        att.data.foreach_set("vector", np.ascontiguousarray(fibers, np.float32).ravel())
    o = bpy.data.objects.new(name, m)
    col.objects.link(o)
    if mat is not None:
        m.materials.append(mat)
    if parent:
        o.parent = root
    return o


def tube_faces(n, m, batch=1):
    a = np.arange((n - 1) * m).reshape(-1, m)
    b = np.roll(a, -1, axis=1)
    faces = np.stack([a, b, b + m, a + m], axis=-1).reshape(-1, 4)
    return (faces[None, :, :] + np.arange(batch)[:, None, None] * (n * m)).reshape(-1, 4)


def spline(X, n):
    X = np.array(X)
    dist = np.linalg.norm(np.diff(X[:, :3], axis=0), axis=1)
    s = np.r_[0, np.cumsum(dist)]
    s = s / s[-1]
    grad = np.gradient(X, s, axis=0)
    grad[1:-1] *= 0.83
    q = np.linspace(0, 1, n)
    id = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(s) - 2)
    h = (s[id + 1] - s[id])[:, None]
    t = (q[:, None] - s[id, None]) / h
    return (
        (1 - 3 * t * t + 2 * t**3) * X[id]
        + (3 * t * t - 2 * t**3) * X[id + 1]
        + t * (1 - t) ** 2 * grad[id] * h
        - t * t * (1 - t) * grad[id + 1] * h
    )


def basis(line):
    t = norm(np.gradient(line, axis=0))
    aux = np.array([0.0, 0.0, 1.0])
    if np.max(abs(t @ aux)) > 0.93:
        aux = np.array([0.0, 1.0, 0.0])
    l = norm(np.cross(aux, t))
    u = np.cross(t, l)
    return t, l, u


def cell_noise(rng, s, a, ns, na):
    vals = rng.uniform(-1, 1, (ns + 2, na))
    us = s * ns
    ua = a * na
    v = np.floor(us).astype(int)
    u = np.floor(ua).astype(int)
    b = smooth(us - v)
    c = smooth(ua - u)
    return mix(
        mix(vals[v, u % na], vals[v, (u + 1) % na], c),
        mix(vals[v + 1, u % na], vals[v + 1, (u + 1) % na], c),
        b,
    )


# Actual 3D shell and sculpted fibres
barkmat = shad("灰褐皮层 · 纵裂与地衣", "bark")
ringmat = shad("层叠的木质纤维", "cut")
stemmat = shad("芽柄和细茎", "moss")
leafmat = shad("薄叶 · 正反面透光", "leaf")
fernmat = shad("孢子叶 · 细透射", "fern")
mossmat = shad("苔藓 · 顶部焦黄", "moss")
MAIN = [
    (314, 348, 0.029, 0.029),
    (320, 349, 0.030, 0.031),
    (327, 348, 0.032, 0.033),
    (340, 346, 0.033, 0.030),
    (355, 339, 0.039, 0.033),
    (368, 336, 0.043, 0.034),
    (378, 334, 0.048, 0.040),
    (390, 332, 0.051, 0.033),
    (405, 329, 0.053, 0.027),
    (417, 324, 0.064, 0.027),
    (424, 321, 0.069, 0.027),
    (436, 317, 0.075, 0.032),
    (446, 315, 0.081, 0.028),
    (456, 310, 0.097, 0.025),
    (465, 298, 0.108, 0.024),
    (469, 294, 0.110, 0.028),
    (479, 295, 0.119, 0.025),
    (496, 286, 0.129, 0.025),
    (513, 281, 0.143, 0.020),
    (523, 274, 0.155, 0.020),
    (528, 262, 0.165, 0.023),
    (538, 247, 0.191, 0.019),
    (540, 240, 0.198, 0.019),
    (551, 235, 0.203, 0.018),
    (559, 227, 0.203, 0.024),
    (571, 227, 0.21, 0.019),
    (581, 221, 0.214, 0.018),
    (601, 221, 0.201, 0.016),
    (607, 222, 0.191, 0.021),
    (624, 231, 0.159, 0.015),
    (635, 232, 0.148, 0.015),
    (646, 240, 0.128, 0.017),
    (662, 236, 0.109, 0.013),
    (678, 240, 0.087, 0.016),
    (691, 246, 0.063, 0.013),
    (709, 249, 0.036, 0.012),
    (727, 255, 0.0092, 0.009),
    (752, 256, 0.0085, 0.0052),
    (774, 260, 0.0075, 0.0018),
]
SIDE = [
    [
        (353, 340, 0.039, 0.015),
        (343, 334, 0.055, 0.011),
        (337, 326, 0.086, 0.0085),
        (335, 322, 0.098, 0.007),
    ],
    [
        (431, 321, 0.070, 0.014),
        (438, 308, 0.094, 0.011),
        (437, 304, 0.106, 0.009),
        (440, 301, 0.112, 0.0061),
    ],
    [(436, 302, 0.138, 0.005), (441, 302, 0.109, 0.004), (443, 300, 0.111, 0.0028)],
    [
        (467, 294, 0.101, 0.012),
        (460, 290, 0.138, 0.008),
        (458, 283, 0.15, 0.006),
        (452, 279, 0.159, 0.0046),
    ],
    [
        (497, 285, 0.129, 0.017),
        (506, 287, 0.125, 0.013),
        (508, 293, 0.119, 0.012),
        (511, 297, 0.101, 0.009),
        (511, 302, 0.095, 0.006),
        (514, 304, 0.091, 0.005),
    ],
    [(538, 242, 0.211, 0.007), (535, 235, 0.244, 0.005), (533, 232, 0.252, 0.0042)],
    [
        (601, 220, 0.202, 0.010),
        (606, 228, 0.178, 0.0092),
        (617, 243, 0.148, 0.008),
        (624, 251, 0.137, 0.006),
        (639, 251, 0.143, 0.0044),
    ],
    [(622, 250, 0.141, 0.0036), (625, 255, 0.125, 0.0026), (628, 257, 0.122, 0.0017)],
    [
        (646, 240, 0.128, 0.009),
        (650, 237, 0.142, 0.006),
        (650, 235, 0.149, 0.005),
        (652, 234, 0.154, 0.004),
    ],
    [
        (678, 240, 0.087, 0.011),
        (678, 224, 0.126, 0.010),
        (681, 218, 0.14, 0.008),
        (677, 208, 0.165, 0.006),
        (678, 202, 0.181, 0.004),
        (674, 190, 0.202, 0.0026),
        (675, 186, 0.217, 0.0013),
    ],
    [(677, 209, 0.165, 0.005), (683, 203, 0.169, 0.0038), (687, 200, 0.174, 0.0018)],
    [
        (709, 249, 0.036, 0.009),
        (713, 256, 0.021, 0.007),
        (718, 260, 0.011, 0.007),
        (720, 265, 0.005, 0.0043),
    ],
    [(737, 255, 0.008, 0.0045), (739, 250, 0.022, 0.004), (737, 247, 0.029, 0.0028)],
    [(394, 332, 0.050, 0.015), (393, 325, 0.077, 0.011), (399, 320, 0.097, 0.0065)],
    [(556, 225, 0.233, 0.009), (561, 228, 0.240, 0.006), (567, 228, 0.245, 0.004)],
]


def make_twig(coords, idx, main=False, custom=False):
    rng = np.random.default_rng(93013 + idx * 17)
    ctrl = np.array(coords) if custom else np.array([pt(*p) for p in coords])
    n, m = (926, 112) if main else (max(60, 31 * len(ctrl)), 36)
    track = spline(ctrl, n)
    center = track[:, :3]
    rad = np.maximum(0.0008, track[:, 3:4])
    t, l, u = basis(center)
    s = np.linspace(0, 1, n)[:, None]
    a = np.arange(m)[None, :] / m
    f0 = cell_noise(rng, s, a, 8 if main else 4, 7)
    f1 = cell_noise(rng, s, a, 35 if main else 9, 14)
    b = a + 0.035 * f0 + 0.016 * f1 + 0.012 * np.sin(s * 62 + a * 5.1 * np.pi)
    ridges = cell_noise(rng, s, b, 33 if main else 9, 23 if main else 13)
    hollows = cell_noise(rng, s, b, 96 if main else 19, 49 if main else 19)
    crack = np.power(np.clip((0.225 - np.abs(ridges)) / 0.225, 0, 1), 2)
    dry = cell_noise(rng, s, a, 124 if main else 22, 27)
    pits = cell_noise(rng, s, a, 311 if main else 35, 42)
    rings = 2 * np.pi * a
    surf = rad * (
        1
        + 0.074 * f0
        + 0.038 * f1
        + 0.073 * ridges
        + 0.043 * hollows
        - 0.083 * crack
        + 0.020 * dry
        + 0.018 * pits
    )
    dirs = l[:, None] * np.cos(rings)[:, :, None] + u[:, None] * np.sin(rings)[:, :, None]
    edge_disp = (
        (0.0018 * pits + 0.0024 * hollows + 0.006 * f0 + 0.005 * dry)
        * (np.exp(-s * 144) + np.exp(-(1 - s) * 136))
        if main
        else rad * (pits * 0.09 + dry * 0.1) * (np.exp(-s * 55) + np.exp(-(1 - s) * 55))
    )
    vs = center[:, None] + dirs * surf[:, :, None] + edge_disp[:, :, None] * t[:, None]
    if main:
        vs[:, :, 2] = np.maximum(-0.001, vs[:, :, 2])
    tint = (
        1.0
        + 0.24 * f0
        + 0.24 * f1
        + 0.18 * ridges
        + 0.18 * hollows
        + 0.15 * dry
        + 0.13 * pits
        - 0.57 * crack
    )[:, :, None] * np.array([0.234, 0.188, 0.153])
    al = smooth((dry + 0.22 * f1 - 0.26) / 0.61)[:, :, None]
    tint = tint * (1 - al * 0.41) + np.array([0.153, 0.15, 0.143]) * al
    # Irregular grey-blue crustose lichen and the warmer wood exposed by peeling.
    chalk = cell_noise(rng, s, a, 31 if main else 12, 11)
    ivory = smooth((0.77 * chalk + 0.33 * dry + 0.23 * hollows - 0.55) / 0.21)[:, :, None]
    tint = mix(tint, np.array([0.53, 0.513, 0.43]) * (0.8 + 0.21 * dry[:, :, None]), ivory * 0.88)
    flay = smooth((-0.79 * chalk - 0.41 * ridges + 0.24 * dry - 0.54) / 0.25)[:, :, None]
    tint = mix(tint, np.array([0.357, 0.217, 0.111]) * (0.89 + 0.16 * dry[:, :, None]), flay * 0.69)
    fiber = np.stack(
        [
            s.repeat(m, axis=1) * np.linalg.norm(np.diff(center, axis=0), axis=1).sum() * 6,
            np.cos(2 * np.pi * b) * rad * 46,
            np.sin(2 * np.pi * b) * rad * 46,
        ],
        axis=-1,
    )
    mesh(
        ("枯枝主干" if main else "干枯细枝") + " %02d" % idx,
        vs,
        tube_faces(n, m),
        barkmat,
        colors=tint,
        fibers=fiber,
    )
    for end in [0, -1]:
        edge = vs[end]
        r = rad[end, 0]
        loops = 54 if main and end == 0 else 7
        fracs = np.linspace(1.0, 0.001, loops)[:, None]
        base = center[end]
        dn = t[end] * (1 if end == -1 else -1)
        cap = base[None, None] + fracs[:, :, None] * (edge[None] - base[None, None])
        rgn = (
            fracs
            + (np.sin(5 * rings) * 0.022 + np.sin(9 * rings) * 0.009 + np.cos(2 * rings) * 0.025) * fracs
        )
        ringtone = (
            0.89 + 0.20 * np.sin(49 * rgn) + 0.09 * np.cos(93 * rgn) + rng.uniform(-0.15, 0.15, rgn.shape)
        )
        cap = (
            cap
            + dn * (r * (0.042 * ringtone - 0.08) + rng.uniform(-0.00019, 0.00019, rgn.shape))[:, :, None]
        )
        cap[0] = edge
        clr = ringtone[:, :, None] * np.array([0.415, 0.285, 0.162])
        clr[fracs[:, 0] > 0.79] *= 0.51
        for a0 in (0.36, 0.78, 0.952, 0.05):
            cr = (np.abs(a + 0.01 * np.sin(fracs * 12) - a0) < 0.009) & (fracs > rng.uniform(0.42, 0.79))
            clr[cr] *= 0.17
        polys = tube_faces(loops, m)
        if end == 0:
            polys = polys[:, ::-1]
        mesh("断面 %02d.%d" % (idx, end), cap, polys, ringmat, colors=clr)
    return center, t, l, u, rad[:, 0], vs


line, tan, side, up, radius, shell = make_twig(MAIN, 0, True)
trees = []
for i, coord in enumerate(SIDE):
    anchor = pt(*coord[0])
    if i == 2:
        other = trees[1][0]
    elif i == 7:
        other = trees[6][0]
    elif i == 10:
        other = trees[9][0]
    else:
        other = line
    idx = int(np.argmin(np.linalg.norm(other - anchor[:3], axis=1)))
    arr = np.array([pt(*p) for p in coord])
    arr[0, :3] = other[idx]
    trees.append(make_twig(arr, i + 1, custom=True))
pivot = unproject(375, 335, 0.048)
# Paired spurs at the thumb, both part of the same rigid fork.
for j, xyz in enumerate(
    [
        [[0.011, -0.043, 0.019], [0.005, -0.097, 0.050], [-0.012, -0.113, 0.060]],
        [[-0.039, 0.028, -0.016], [-0.068, 0.07, -0.031], [-0.071, 0.103, -0.038]],
    ]
):
    ctrl = np.vstack([np.r_[pivot, 0.027], np.c_[pivot + np.array(xyz), [0.022, 0.015, 0.0095]]])
    make_twig(ctrl, 17 + j, custom=True)


def bark_plates():
    rng = np.random.default_rng(914)
    # Chipped bark shells and curled slivers aligned to the actual trunk.
    N = 1140
    m = 7
    d = 4
    i = rng.integers(0, len(line) - 36, N)
    j = rng.integers(0, 112, N)
    length = rng.integers(5, 32, N)
    width = rng.uniform(0.86, 6.75, N)
    v = np.linspace(0, 1, m)[None, :, None]
    w = np.linspace(-1, 1, d)[None, None, :]
    a = np.round(
        i[:, None, None] + length[:, None, None] * v + w * rng.uniform(-1.0, 1.0, (N, 1, 1))
    ).astype(int)
    q = np.round(
        j[:, None, None]
        + w * width[:, None, None] * 0.5 * (0.59 + 0.42 * np.sin(v * np.pi))
        + v * rng.uniform(-2.7, 2.7, (N, 1, 1))
    ).astype(int)
    a = np.clip(a, 0, len(line) - 1)
    q %= 112
    p = shell[a, q]
    r = radius[a]
    p = (
        p
        + norm(p - line[a])
        * r[:, :, :, None]
        * (v**2 * rng.uniform(0.018, 0.16, (N, 1, 1)) - 0.01 - 0.03 * w**2)[:, :, :, None]
    )
    z = rng.uniform(0.55, 1.43, (N, 1, 1)) * (1.0 - w * 0.21) * (0.83 + 0.24 * v)
    colors = z[:, :, :, None] * np.array([0.224, 0.188, 0.156])
    faces = grid(N, m, d)
    mesh(
        "脱落中的树皮 · 1140 枚",
        p,
        faces,
        barkmat,
        colors=colors,
        fibers=p * [9, 72, 96],
        smoothshade=False,
    )


def grid(count, rows, cols):
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).ravel()
    polys = np.stack([i, i + 1, i + 1 + cols, i + cols], axis=1)
    return (polys[None] + np.arange(count)[:, None, None] * (rows * cols)).reshape(-1, 4)


bark_plates()


def grip_knot():
    # Carry bark splinters and the forks through the same local deformation.
    # The irregularity gives both pads a continuous contact patch.
    mid = int(np.linalg.norm(line - pivot, axis=1).argmin())
    tangent = line[mid + 24] - line[mid - 24]
    tangent /= np.linalg.norm(tangent)
    for obj in woodcol.objects:
        if obj.type != "MESH":
            continue
        xyz = np.empty(len(obj.data.vertices)*3, "f")
        obj.data.vertices.foreach_get("co", xyz)
        p = xyz.reshape(-1, 3)
        s = (p - pivot) @ tangent
        radial = p - pivot - s[:, None] * tangent
        shape = np.exp(-((s - .007)/.103)**4)
        shape *= np.clip((.121 - np.linalg.norm(radial, axis=1))/.058, 0, 1)
        offset = (radial * [.13, .255, .22] + [0, -.0015, .0004]) * shape[:, None]
        offset[:, 2] = np.maximum(np.minimum(0, .0001 - p[:, 2]), offset[:, 2])
        p += offset
        obj.data.vertices.foreach_set("co", xyz)
        obj.data.update()


grip_knot()


def mkplane(name, size, height, mat):
    o = mesh(
        name,
        [[-size, -size, height], [size, -size, height], [size, size, height], [-size, size, height]],
        [[0, 1, 2, 3]],
        mat,
        stagecol,
        parent=False,
    )
    return o


paper = mkplane(
    "实拍接触面 · 阴影与反射",
    12,
    0,
    shad("漫反射承接面", color=tuple(data.get("surface_rgb", (0.84, 0.798, 0.756)))),
)
paper.is_shadow_catcher = True


def area(label, xyz, w, h, watts, rgb, look=(0.03, -0.27, 0.04)):
    lamp = bpy.data.lights.new(label, "AREA")
    lamp.energy = watts
    lamp.shape = "RECTANGLE"
    lamp.size = w
    lamp.size_y = h
    lamp.color = rgb
    o = bpy.data.objects.new(label, lamp)
    stagecol.objects.link(o)
    o.location = xyz
    o.rotation_euler = (Vector(look) - Vector(xyz)).to_track_quat("-Z", "Y").to_euler()
    return o


window_side = float(data.get("light_side", 1.0))
key = area("漫射窗光", (2.29 * window_side, 1.11, 5.98), 3.89, 2.79, 175, (1.0, 0.964, 0.917))
fill = area("柔光 · 正面填充", (-2.15 * window_side, -3.0, 3.92), 3.8, 4.5, 21, (0.94, 0.97, 1.0))
strip = area("天花板条形反射", (-2.35 * window_side, 1.76, 4.65), 1.17, 0.62, 14, (1.0, 0.987, 0.96))
bounce = area("纸面上方的冷色天光", (-0.5, 1.9, 2.41), 1.72, 0.74, 5.7, (0.86, 0.943, 1.0))
cam = bpy.data.objects.new("实拍镜头 · 跟踪", bpy.data.cameras.new("Matched camera"))
stagecol.objects.link(cam)
sc.camera = cam
cam.data.type = "PERSP"
cam.data.lens = 36 * F / 960
cam.data.sensor_width = 36
cam.data.sensor_fit = "HORIZONTAL"
cam.data.clip_start = 0.05
cam.data.clip_end = 90
cam.data.dof.use_dof = False


def lens_pose(frame):
    # Apply the fitted similarity to the camera before ray tracing. This
    # keeps both passes registered even if the base briefly crosses an edge.
    pose = mat4(data["camera"][frame])
    if "surface_lock" not in data:
        return pose
    correction = np.asarray(data["surface_lock"][frame])
    u, v = correction[:2, 0]
    cx, cy, _ = correction @ [480., 270., 1.]
    cam.data.lens = 36 * F * np.hypot(u, v) / 960
    cam.data.shift_x = (480 - cx)/960
    cam.data.shift_y = (cy - 270)/960
    return pose @ Matrix.Rotation(float(np.arctan2(v,u)),4,'Z')


def position(frame):
    cam.matrix_world = lens_pose(frame)
    root.matrix_world = mat4(data["twig"][frame]) @ Matrix.Scale(scale0, 4)
    root.hide_render = frame < entry


def stage_render():
    r = sc.render
    r.resolution_x = 3840
    r.resolution_y = 2160
    r.resolution_percentage = 100
    r.engine = "CYCLES"
    r.film_transparent = True
    r.use_compositing = False
    r.use_sequencer = False
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "16"
    r.image_settings.exr_codec = "ZIP"
    cy = sc.cycles
    cy.device = "GPU"
    cy.samples = 128
    cy.use_denoising = True
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.015
    cy.adaptive_min_samples = 12
    cy.max_bounces = 6
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 3
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 8
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 4.0
    r.use_persistent_data = True
    sc.view_settings.view_transform = "Standard"
    sc.render.use_motion_blur = False
    sc.render.use_border = True
    sc.render.use_crop_to_border = True
    sc.render.image_settings.compression = 18


def crop(frame, thin=False):
    # Project subject bounds and contact positions. Extra room covers soft shadows,
    # focus, shutter travel and the fading edge of the catcher in the compositor.
    full = [0, 0, 960, 540]
    if frame < data["land"] + 2 or thin:
        return full
    bpy.context.view_layer.update()
    boxes = []
    for o in sc.objects:
        if o.type != "MESH" or o == paper or o.hide_render or not len(o.data.vertices):
            continue
        box = np.array(o.bound_box, dtype="f")
        A = np.array(o.matrix_world)
        boxes.append(box @ A[:3, :3].T + A[:3, 3])
    if not boxes:
        return full
    pts = np.vstack(boxes)
    floor = pts.copy()
    floor[:, 2] = 0.0
    keypos = np.array(key.location)
    ratios = keypos[2] / np.maximum(0.5, keypos[2] - pts[:, 2:])
    shadow = keypos + (pts - keypos) * ratios
    world = np.vstack([pts, floor, shadow])
    A = np.array(cam.matrix_world.inverted())
    xyz = world @ A[:3, :3].T + A[:3, 3]
    if xyz[:, 2].max() > -0.06:
        return full
    f = cam.data.lens * 960 / 36
    center = [480 - 960*cam.data.shift_x, 270 + 960*cam.data.shift_y]
    xy = xyz[:, :2] / (-xyz[:, 2:]) * [f, -f] + center
    base = np.array([960, 540])
    lo = np.clip(np.floor((xy.min(0) - 55.0) / 8.0) * 8, 0, base).astype(int)
    hi = np.clip(np.ceil((xy.max(0) + 55.0) / 8.0) * 8, 0, base).astype(int)
    if (hi - lo).min() < 120:
        return full
    return [int(v) for v in (*lo, *hi)]


def set_crop(box):
    x0, y0, x1, y1 = box
    r = sc.render
    # Keep normalized borders safely within their target pixel at all working percentages.
    r.border_min_x = (x0 + 0.006) / 960
    r.border_min_y = (540 - y1 + 0.006) / 540
    r.border_max_x = min(1.0, (x1 + 0.006) / 960)
    r.border_max_y = min(1.0, (540 - y0 + 0.006) / 540)


def hardware():
    # Probe only live devices of the requested backend, never stale preferences.
    modes = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI", "CPU")
    request = os.getenv("SPRING_DEVICE", "AUTO").strip().upper() or "AUTO"
    if request != "AUTO" and request not in modes:
        raise ValueError("SPRING_DEVICE must be AUTO or " + ", ".join(modes))
    p = bpy.context.preferences.addons["cycles"].preferences
    for mode in modes if request == "AUTO" else (request,):
        if mode == "CPU":
            sc.cycles.device = "CPU"
            try:
                active = [d.name for d in p.get_devices_for_type("CPU") if d.type == "CPU"]
            except (ValueError, TypeError, RuntimeError, AttributeError):
                active = []
            if not active:
                import platform

                active = [platform.processor() or platform.machine() or "CPU"]
        else:
            try:
                p.compute_device_type = mode
                ids = {d.id for d in p.get_devices_for_type(mode) if d.type == mode}
                if not ids:
                    continue
                for d in p.devices:
                    d.use = d.type == mode and d.id in ids
                active = [d.name for d in p.devices if d.use and d.type == mode]
                if not active:
                    continue
                sc.cycles.device = "GPU"
            except (ValueError, TypeError, RuntimeError, AttributeError) as ex:
                print("DEVICE_UNAVAILABLE", mode, str(ex)[:180], flush=True)
                continue
        sc["runtime_gpu"] = ",".join(active) if mode != "CPU" else ""
        print("ACTIVE_DEVICE", mode, active, flush=True)
        yield mode, active
    raise RuntimeError("Requested Cycles device unavailable: " + request)


stage_render()

# Each colony has persistent, individually seeded roots. The mantle wraps the
# bark and rolls away from the hand. Buds reach first, then stems and fronds.
Z = np.array([0.0, 0.0, 1.0])
Y = np.array([0.0, 1.0, 0.0])
X = np.array([1.0, 0.0, 0.0])
tau = 2 * np.pi


def sample(A, u):
    idx = sat(u) * (len(A) - 1.0001)
    a = idx.astype(int)
    b = idx - a
    return A[a] + (A[a + 1] - A[a]) * (b if A.ndim == 1 else b[:, None])


def blur1(A, num):
    k = np.exp(-0.5 * (np.arange(-num * 3, num * 3 + 1) / num) ** 2)
    k /= k.sum()
    return np.stack(
        [np.convolve(np.pad(x, (num * 3, num * 3), "edge"), k, "valid") for x in A.T], axis=-1
    )


Tr = norm(blur1(tan, 19))
Sr = norm(np.cross(Z, Tr))
Ur = np.cross(Tr, Sr)


def curve(seq, f):
    k = np.array(seq, dtype=float)
    idx = np.clip(np.searchsorted(k[:, 0], f) - 1, 0, len(k) - 2)
    a = k[idx]
    b = k[idx + 1]
    t = step(a[..., 0], b[..., 0], f)
    return mix(a[..., 1], b[..., 1], t)


# A single excursion across the real bend. Tangents are continuous even where
# it hesitates, and clamp to zero when changing direction.
MOVE = [
    (48, 0.142),
    (66, 0.146),
    (77, 0.177),
    (84, 0.198),
    (88, 0.196),
    (94, 0.229),
    (104, 0.338),
    (115, 0.448),
    (122, 0.472),
    (130, 0.437),
    (136, 0.466),
    (150, 0.615),
    (165, 0.744),
    (174, 0.780),
    (182, 0.776),
    (188, 0.762),
    (196, 0.713),
    (209, 0.571),
    (225, 0.367),
    (236, 0.264),
    (245, 0.225),
    (253, 0.234),
    (266, 0.232),
    (282, 0.232),
]
REACH = [
    (50, 0),
    (57, 0.083),
    (64, 0.365),
    (72, 0.747),
    (81, 0.933),
    (86, 0.951),
    (92, 0.838),
    (102, 1.032),
    (114, 1.095),
    (122, 1.056),
    (130, 0.966),
    (143, 1.128),
    (153, 1.129),
    (168, 1.031),
    (177, 0.969),
    (187, 0.947),
    (199, 1.041),
    (215, 1.111),
    (231, 1.054),
    (242, 1.083),
    (250, 1.105),
    (266, 1.086),
]
HEIGHT = [
    (51, 0),
    (61, 0.272),
    (69, 0.675),
    (77, 0.913),
    (85, 1.022),
    (92, 0.831),
    (103, 0.991),
    (118, 1.063),
    (124, 1.021),
    (132, 1.104),
    (146, 1.122),
    (156, 1.041),
    (169, 1.103),
    (179, 1.138),
    (187, 1.043),
    (202, 1.095),
    (221, 1.10),
    (239, 1.193),
    (248, 1.19),
    (258, 1.126),
    (272, 1.16),
]
ROLL = [
    (51, -0.48),
    (79, 0.034),
    (86, 0.177),
    (94, -0.185),
    (108, -0.698),
    (118, -0.481),
    (130, 0.264),
    (149, -0.173),
    (161, -0.25),
    (177, 0.32),
    (190, -0.136),
    (207, -0.203),
    (222, 0.136),
    (235, 0.174),
    (249, -0.028),
    (264, 0.054),
    (278, 0.035),
]


def crawl(t):
    p = np.asarray(MOVE, dtype=np.float64)
    x = p[:, 0]
    y = p[:, 1]
    h = np.diff(x)
    r = np.diff(y) / h
    tang = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        if r[i - 1] * r[i] > 0:
            a = 2 * h[i] + h[i - 1]
            b = h[i] + 2 * h[i - 1]
            tang[i] = (a + b) / (a / r[i - 1] + b / r[i])
    j = np.clip(np.searchsorted(x, t) - 1, 0, len(h) - 1)
    u = sat((t - x[j]) / h[j])
    return (
        y[j]
        + (y[j + 1] - y[j]) * u * u * (3.0 - 2.0 * u)
        + h[j] * u * (1 - u) * ((1 - u) * tang[j] - u * tang[j + 1])
    )


def axis_at(f, ss, phase, second=False, stiff=0.0):
    noise = phase * 0.31 + ss * 1.8
    if second:
        t = f - 0.4 * phase
        pos = curve(
            [
                (181, 0.789),
                (196, 0.774),
                (207, 0.815),
                (222, 0.771),
                (233, 0.787),
                (241, 0.788),
                (248, 0.788),
                (263, 0.786),
            ],
            t,
        )
        scale = curve(
            [
                (178, 0.055),
                (191, 0.067),
                (199, 0.155),
                (210, 0.262),
                (215, 0.225),
                (229, 0.405),
                (237, 0.502),
                (246, 0.594),
                (252, 0.571),
                (266, 0.56),
            ],
            t,
        )
        breath = curve(
            [
                (180, 0.115),
                (192, 0.235),
                (202, 0.387),
                (211, 0.52),
                (216, 0.37),
                (228, 0.65),
                (237, 0.732),
                (247, 0.954),
                (255, 0.851),
                (266, 0.912),
            ],
            t,
        )
        roll = curve(
            [
                (181, -0.69),
                (208, -0.51),
                (216, 0.22),
                (227, -0.27),
                (246, 0.144),
                (256, -0.135),
                (272, -0.03),
            ],
            t,
        )
        grow = step(180 + phase * 3 + abs(ss) * 5, 202 + phase * 2 + ss * 3, f)
        sway = (0.36 * np.sin(0.53 * (t - 237) + noise) * np.exp(-np.maximum(0, t - 243) * 0.11)) * (
            0.06 + 0.94 * step(218, 243, t)
        )
    else:
        # Different bands take the load in sequence. The forward end finds
        # purchase before the back catches up, with almost no jitter at rest.
        direction = 1.0 - 2.0 * step(175, 186, f)
        activity = (
            step(84, 99, f)
            * (1.0 - 0.81 * step(110, 118, f) * (1.0 - step(131, 144, f)))
            * (1.0 - step(236, 250, f))
        )
        cycle = 2 * np.pi * (f - 90) / 19.0 - direction * ss * 2.8
        t = (
            f
            - 0.21 * phase
            - stiff * (1.96 + 0.55 * phase)
            + activity * (direction * ss * 2.08 + 1.06 * np.sin(cycle + 0.21 * phase))
        )
        pos = crawl(t)
        scale = curve(REACH, t)
        breath = curve(HEIGHT, t)
        roll = curve(ROLL, t)
        grow = step(49.0 + phase * 1.5 + abs(ss) * 15, 72 + phase * 2 + abs(ss) * 11, t)
        sway = (
            np.sin((t + noise) * 0.327) * (0.045 + 0.052 * step(82, 108, t)) * (1.0 - step(231, 268, t))
        )
    pos2 = pos if second else crawl(t - 1.0)
    velo = np.clip((pos - pos2) * 37, -0.67, 0.67)
    # Body compression is greatest at a reversal, not midway through a run.
    c = pos + ss * (0.213 if second else 0.239) * scale
    c = np.where(
        c < 0.012,
        0.012 + 0.006 * np.tanh((c - 0.012) / 0.027),
        np.where(c > 0.978, 0.978 + 0.016 * np.tanh((c - 0.978) / 0.023), c),
    )
    volume = breath * grow * (1 + 0.018 * np.sin(noise * 1.91 + t * 0.227) * (1 - step(240, 269, t)))
    return c, volume, roll, velo, sway


def orient(dir):
    # Tangent field with no threshold flips near upright stems.
    x, y, z = dir[..., 0], dir[..., 1], dir[..., 2]
    d = np.maximum(1.0 + z, 1e-6)
    v = norm(np.stack([1 - x * x / d, -x * y / d, -x], axis=-1))
    return v, np.cross(dir, v)


def skins(path, rad, N=5, delta=0):
    dd = norm(np.gradient(path, axis=1))
    v1, v2 = orient(dd[:, 0])
    v2 = norm(np.cross(dd, v1[:, None]))
    v1 = norm(np.cross(v2, dd))
    angle = np.arange(N) * (tau / N) + delta
    return (
        path[:, :, None]
        + (
            np.cos(angle)[None, None, :, None] * v1[:, :, None]
            + np.sin(angle)[None, None, :, None] * v2[:, :, None]
        )
        * rad[:, :, None, None]
    )


def clamp_floor(p):
    z = p[..., 2]
    p[..., 2] = np.where(z < 0.025, 0.0013 + 0.0237 * np.exp(np.minimum(0, (z - 0.025) / 0.0237)), z)
    return p


active_plants = {}
showing = set()


def geo(label, vs, faces, mat, colors, sm=True):
    if label not in active_plants:
        obj = mesh(label, vs, faces(), mat, vegcol, colors=colors(), fibers=vs, smoothshade=sm)
        active_plants[label] = obj
    else:
        obj = active_plants[label]
        obj.data.vertices.foreach_set("co", np.ascontiguousarray(vs, dtype=np.float32).ravel())
        obj.data.update()
    obj.hide_render = False
    obj.hide_viewport = False
    showing.add(label)


def place(f, n, seed, second=False, typ=0, stiff=0.0):
    rng = np.random.default_rng(seed + int(second) * 6107)
    rnd = lambda a, b: rng.uniform(a, b, n)
    # clumps sharing coloration and habit, more space between crowns
    groups = 28 if second else 56
    group = rng.integers(0, groups, n)
    core = rng.uniform(-0.993, 0.993, groups)
    spread = 0.043 if not second else 0.057
    ss = np.clip(core[group] + rng.normal(0, spread, n), -1, 1)
    phase = rnd(-1, 1)
    ang0 = rng.uniform(-2.95, 2.96, groups)
    angle = ang0[group] + rng.normal(0, 0.24, n)
    if typ == 0:
        ss = rnd(-1, 1)
        angle = rnd(-np.pi, np.pi)
    elif typ == 1:
        angle *= 0.85
    elif typ == 2:
        ss = rnd(-0.97, 0.99)
        angle = rnd(-1.66, 1.63)
    elif typ == 3:
        ss = rnd(-0.95, 0.952)
        angle = rnd(-1.16, 1.22)
        # Known individual fronds at opposite ends, plus wild unpaired fronds.
        ss[:5] = [-0.91, -0.534, -0.22, 0.54, 0.9]
        angle[:5] = [-0.27, 0.18, -0.38, -0.68, 0.14]
    elif typ == 4:
        ss = rnd(-0.99, 0.989)
        angle = rnd(-2.73, 2.78)
    elif typ == 5:
        ss = rnd(-0.97, 0.97)
        angle = rnd(-1.01, 1.4)
    q, vol, roll, velo, sway = axis_at(f, ss, phase, second, stiff)
    P = sample(line, q)
    T = norm(sample(Tr, q))
    S = norm(sample(Sr, q))
    U = np.cross(T, S)
    a = angle + roll + ss * 0.39 + 0.18 * np.sin(8.0 * ss + 1.31)
    w = step(0.26, 0.037, P[:, 2])
    a = mix(a, 1.38 * np.tanh(a / 1.4), w)
    D = norm(np.cos(a)[:, None] * U + np.sin(a)[:, None] * S)
    r = sample(radius, q)
    root = P + D * (r * 0.774)[:, None]
    tail = np.sin(ss * 11 + 2.1) + np.cos(ss * 18 + 0.3) + 0.53 * np.sin(ss * 31.3)
    lumps = 1 + 0.088 * tail + 0.122 * np.sin(4 * a + ss * 7) - 0.108 * np.cos(ss * 14 + 1.23)
    form = (0.49 + 0.51 * (1.0 - np.abs(ss) ** 3.7)) * (0.98 + 0.095 * np.cos(ss * 6.4 - 0.4))
    if typ in [2, 3, 5]:
        form = 0.23 + 0.77 * form
    fade = step(0.32, 0.995, (-ss if second else ss))
    form *= 1.0 - (0.31 if typ != 3 else 0.17) * fade
    if second:
        form *= 0.926 if typ != 3 else 0.989
    body = np.maximum(
        0.00018,
        vol
        * form
        * lumps
        * (1.0 + 0.084 * np.sin(ss * 13.0 - 0.88) + 0.061 * np.sin(ss * 21.26 + 3.4 * a)),
    )
    # A side-facing sprout turns up before meeting the paper.
    clearance = step(0.21, 0.024, root[:, 2])
    rise = clearance * np.maximum(0.0, -D[:, 2] + 0.21)
    Ds = D.copy()
    Ds[:, 2] += 0.66 * rise
    Ds += S * (np.tanh(4.0 * np.sin(a)) * 0.33 * rise)[:, None]
    Ds = norm(Ds)
    W = norm(np.cross(T, Ds))
    lean = (
        T * (0.29 * ss - 0.24 * velo + sway * 0.16)[:, None]
        + W * (0.061 * np.sin(phase * 7.8 + ss * 13.5) + 0.19 * roll)[:, None]
    )
    spread = Ds + 0.36 * lean
    return rng, ss, body, root, Ds, spread, T, W, lean, phase, group, vol, velo, sway


def colorpick(rng, colors, t):
    vals = np.array(colors)
    v = sat(t) * (len(vals) - 1.00001)
    i = v.astype(int)
    return mix(vals[i], vals[i + 1], (v - i)[:, None])


def repeat_color(co, shape):
    return np.broadcast_to(co, shape)


def carpet(f, second):
    short = "远枝" if second else "近端"
    n = 345 if second else 690
    rng, s, b, root0, D, G, T, W, lean, phase, group, vol, speed, sway = place(f, n, 2304, second, 0)
    rnd = lambda *shape: rng.random(shape)
    k = 7
    l = 9
    L = b * (0.058 + 0.066 * rnd(n))
    R = b * (0.022 + 0.037 * rnd(n))
    hh = np.linspace(0, np.pi, k)[None, :, None]
    aa = tau * np.arange(l)[None, None, :] / l + 1.17 * phase[:, None, None]
    off = G[:, None, :] * (L[:, None, None] * (0.674 - 0.432 * np.cos(hh)))
    ca = T[:, None, None] * np.cos(aa)[..., None] + W[:, None, None] * np.sin(aa)[..., None]
    body = (
        root0[:, None, None]
        + off[:, :, None]
        + ca * ((0.71 + 0.46 * rnd(n, k, l)) * np.sin(hh) * R[:, None, None])[..., None]
    )
    tint = colorpick(
        rng,
        [[0.018, 0.015, 0.006], [0.024, 0.044, 0.008], [0.044, 0.074, 0.011], [0.096, 0.107, 0.022]],
        rnd(n),
    )
    rawcolor = tint[:, None, None] * (0.60 + 0.77 * rnd(n, k, l, 1))
    geo(short + " · 苔垫", clamp_floor(body), lambda: tube_faces(k, l, n), mossmat, lambda: rawcolor)
    # rosettes with short lanceolate leaves, tawny at the root
    copies = 27
    m = n * copies
    p = np.arange(m) // copies
    u = rnd(m)
    phi = tau * rnd(m)
    p1 = np.cos(phi)[:, None] * T[p] + np.sin(phi)[:, None] * W[p]
    a0 = (
        root0[p]
        + (G[p] * (0.62 + 0.37 * u)[:, None]) * L[p, None]
        + p1 * R[p, None] * (rnd(m, 1) ** 0.57)
    )
    ax = norm(G[p] + 0.32 * lean[p] + p1 * rng.uniform(0.13, 1.17, (m, 1)) + 0.075 * Z)
    across = norm(np.cross(ax, T[p] * np.cos(phi)[:, None] + W[p] * np.sin(phi)[:, None]))
    len0 = (0.008 + 0.030 * rnd(m)) * b[p]
    w0 = (0.0017 + 0.0041 * rnd(m)) * b[p]
    v = np.array([0.0, 0.27, 0.67, 1.0])[None, :, None]
    width = np.array([0.34, 1.0, 0.726, 0.012])[None, :, None]
    center = a0[:, None] + len0[:, None, None] * (
        v * ax[:, None] + v * v * (0.18 * p1 + 0.16 * Z)[:, None]
    )
    edges = (
        center[:, :, None]
        + (width * w0[:, None, None])[:, :, None]
        * across[:, None, None]
        * np.array([-0.85, 0.91])[None, None, :, None]
    )
    c1 = colorpick(
        rng,
        [
            [0.022, 0.045, 0.006],
            [0.06, 0.093, 0.008],
            [0.12, 0.142, 0.019],
            [0.158, 0.183, 0.04],
            [0.286, 0.235, 0.069],
        ],
        0.63 * rnd(n)[p] + 0.37 * rnd(m),
    )
    geo(
        short + " · 苔叶",
        clamp_floor(edges),
        lambda: grid(m, 4, 2),
        mossmat,
        lambda: np.broadcast_to(c1[:, None, None, :] * (0.27 + 0.913 * v[:, :, None]), edges.shape),
    )


def leafplates(name, rng, A, direction, across, length, width, clrs, kind=0, fold=0.18, more=0):
    n = len(A)
    rows = 25 if kind == 4 else 13 if kind == 1 else (9 if kind == 0 else 7)
    cols = 7 if kind in (0, 1, 4) else 5
    fwd = norm(direction)
    side1 = norm(across - fwd * np.sum(fwd * across, axis=1)[:, None])
    normal = norm(np.cross(fwd, side1))
    # Consistent botanical folding about a midrib with an uneven margin.
    # Winding follows the petiole continuously as it turns.
    u = np.linspace(0.0, 1.0, rows)[None, :, None]
    v = (
        np.linspace(-1.0, 1.0, cols)[None, None, :]
        if cols == 7
        else np.array([[[-1.0, -0.42, 0.0, 0.42, 1.0]]])
    )
    if cols == 7:
        v = np.array([[[-1.0, -0.75, -0.14, 0.0, 0.14, 0.75, 1.0]]])
    twist = rng.uniform(-0.76, 0.69, (n, 1, 1)) * (u - 0.17)
    cross = side1[:, None] * np.cos(twist) + normal[:, None] * np.sin(twist)
    nor = normal[:, None] * np.cos(twist) - side1[:, None] * np.sin(twist)
    arch = rng.uniform(-0.108, 0.29, (n, 1, 1))
    bend = rng.normal(0.0, 0.105, (n, 1, 1))
    center = A[:, None] + length[:, None, None] * (
        fwd[:, None] * u
        + 4 * arch * u * (1.0 - u) * normal[:, None] * 0.57
        + bend * u * u * side1[:, None]
        - (u**3) * rng.uniform(-0.055, 0.21, (n, 1, 1)) * Z
    )
    margin = rng.uniform(0.93, 1.06, (n, rows, 1))
    if kind == 2:
        margin *= 1.0 + 0.063 * np.cos(u * 6.15 * np.pi)
    if kind == 4:
        profile = (np.maximum(0, np.sin(np.pi * (u**0.906))) ** 0.837) * (1.141 - 0.44 * u)
        profile *= 1.0 + 0.076 * np.cos(u * 20.0 * np.pi) * np.sin(u * np.pi)
    elif kind == 0:
        profile = (np.sin(np.pi * u) ** 0.69) * (0.54 + 0.87 * u)
    elif kind == 1:
        profile = (np.sin(np.pi * (u**1.4)) ** 0.69) * (0.53 + 0.895 * u)
    elif kind == 2:
        profile = (np.sin(np.pi * (u**0.73)) ** 0.6) * (1.39 - 0.75 * u)
    else:
        profile = (np.sin(np.pi * (u**1.18)) ** 0.6) * (0.44 + 1.04 * u)
    profile = np.maximum(0.016, profile) * margin
    w = width[:, None, None] * profile
    rnd = rng.uniform(-0.095, 0.11, (n, rows, 1))
    wrinkled = w * (0.99 + v * rnd)
    crimp = (np.abs(v) ** 1.57 * fold + np.power(1 - np.abs(v), 19) * 0.057) * wrinkled
    p = (
        center[:, :, None]
        + (v * wrinkled)[:, :, :, None] * cross[:, :, None]
        + crimp[:, :, :, None] * nor[:, :, None]
    )
    # New leaves are lighter at the edge. Vein remains physically narrow.
    vscale = (
        0.747
        + 0.38 * u
        + 0.163 * np.power(abs(v), 9)
        + (0.276 if kind == 1 else 0.17) * np.power(1.0 - abs(v), 13)
    )
    col = clrs[:, None, None] * vscale[:, :, :, None]
    new = name not in active_plants
    geo(name, clamp_floor(p), lambda: grid(n, rows, cols), fernmat if kind == 2 else leafmat, lambda: col)
    if new:
        # Local vein coordinates stay glued to each leaf as its stem bends.
        uv = np.empty((n, rows, cols, 3), np.float32)
        uv[..., 0] = u
        uv[..., 1] = v
        uv[..., 2] = 0
        m = active_plants[name].data
        a = m.attributes.new("blade", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", uv.ravel())


def maturity(f, sec, typ, s, phase):
    # Roots first. A smaller generation of rounded leaves opens on the pinch.
    pr = (np.sin(s * 25.19 + phase * 7.03) + 1.0) * 0.5
    if sec:
        first = {4: 184, 1: 190, 2: 213, 3: 206, 5: 211}[typ]
        onset = first + pr * 13.0 + s * 4.0
        width = {4: 13, 1: 19, 2: 16, 3: 21, 5: 23}[typ]
    else:
        first = {4: 48, 1: 54, 2: 63, 3: 59, 5: 64}[typ]
        onset = first + pr * 12.0 + s * 3.0
        if typ in [2, 3, 5]:
            onset = np.where(pr > 0.7, 61.0 + pr * 9.0 + s * 3.0, onset)
        width = {4: 16, 1: 17, 2: 19, 3: 23, 5: 23}[typ]
    return (f - onset) / width


def branchlets(f, sec, typ=1):
    # Three layers of branching phyllotaxis, each with a distinct habit.
    short = ("远梢" if sec else "近端") + [
        "",
        " · 黄杨细叶",
        " · 返青阔叶",
        " · 直立叶",
        " · 软叶蕨藓",
        " · 柔梢",
    ][typ]
    n = int({1: 718, 2: 57, 4: 559, 5: 98}[typ] * (0.53 if sec else 1.0))
    rng, s, b, root0, D, G, T, W, lean, phase, group, vol, velo, sway = place(
        f, n, 1231 + typ * 157, sec, typ, stiff=0.21 if typ == 4 else 0.63
    )

    def U(a, b):
        return rng.uniform(a, b, n)

    birth = maturity(f, sec, typ, s, phase)
    b = b * (0.037 + 0.963 * step(-0.22, 0.86, birth))
    seg = 13
    t = np.linspace(0, 1, seg)[None, :, None]
    lenstem = b * U(*{1: (0.120, 0.224), 2: (0.165, 0.253), 4: (0.089, 0.151), 5: (0.208, 0.33)}[typ])
    if typ == 5:
        lenstem *= 0.98 + 0.22 * np.sin(7 * s + 0.56)
    ft = U(-0.72, 0.73)
    sunward = U(0.21, 0.71)
    if typ == 5:
        sunward += 0.22
    turn = norm(
        D * 0.9 + T * ft[:, None] + lean * 0.96 + sunward[:, None] * Z + W * U(-0.43, 0.48)[:, None]
    )
    bend = (0.17 * sway - 0.077 * velo)[:, None] * T + W * U(-0.113, 0.144)[:, None]
    basepath = root0[:, None] + lenstem[:, None, None] * (
        G[:, None] * (t - t * t)
        + turn[:, None] * t * t
        + (0.14 * Z + lean[:, None] * 0.21) * np.sin(np.pi * t)
        + bend[:, None] * np.sin(1.71 * np.pi * t)
    )
    basepath = clamp_floor(basepath)
    thickness = (
        (0.00318 if typ in [2, 5] else 0.00215)
        * b[:, None]
        * (1.18 - 0.785 * t[:, :, 0])
        * U(0.71, 1.24)[:, None]
    )
    cs = colorpick(
        rng,
        [[0.046, 0.037, 0.013], [0.076, 0.088, 0.020], [0.173, 0.154, 0.038], [0.238, 0.207, 0.082]],
        U(0, 1),
    )
    stem = skins(basepath, thickness)
    geo(
        short + " / 枝轴",
        stem,
        lambda: tube_faces(seg, 5, n),
        stemmat,
        lambda: np.broadcast_to(cs[:, None, None, :] * (0.61 + 0.67 * t[:, :, None]), stem.shape),
    )
    # Alternating pairs are attached to the true stem curve, including the tips.
    count = {1: 8, 2: 5, 4: 11, 5: 12}[typ]
    m = count * n
    each = np.arange(m) // count
    i = np.arange(m) % count
    sgn = (-1.0) ** i

    def V(a, b):
        return rng.uniform(a, b, m)

    s0 = (i // 2 + V(0.0, 0.35)) / (count // 2 + 1)
    along = {1: 0.37, 2: 0.52, 4: 0.23, 5: 0.30}[typ]
    u0 = along + s0 * (1.0 - along)
    u0[i == count - 1] = 0.997
    a = u0 * (seg - 1.001)
    h = a.astype(int)
    L = basepath[each, h]
    R = basepath[each, h + 1]
    stem = norm(R - L)
    A = mix(L, R, (a - h)[:, None])
    # Parallel transport from a persistent root frame to each petiole.
    B = norm(np.cross(W[each], stem) + 0.03 * T[each])
    C = norm(np.cross(stem, B))
    phi0 = U(0, tau)[each]
    phi = phi0 + (i // 2) * {1: 1.55, 2: 2.137, 4: 0.94, 5: 0.61}[typ] + V(-0.31, 0.31)
    E = (np.cos(phi)[:, None] * B + np.sin(phi)[:, None] * C) * sgn[:, None]
    Fw = norm(np.cross(E, stem))
    dirn = norm(E * V(0.49, 0.99)[:, None] + stem * V(0.11, 0.77)[:, None] + Z * V(0.04, 0.54)[:, None])
    mask = i == count - 1
    dirn[mask] = norm(0.25 * E[mask] + 0.95 * stem[mask] + 0.13 * Z)
    open0 = step(0.11, 0.96, birth[each] - 0.22 * s0)
    dirn = norm(mix(stem + 0.05 * E, dirn, (0.18 + 0.82 * open0)[:, None]))
    cross = norm(Fw + V(-0.66, 0.59)[:, None] * stem)
    large = b[each] * V(0.68, 1.17) * (0.72 + 0.27 * np.sin(np.pi * s0) + 0.17 * (i == count - 1))
    lens = large * V(*{1: (0.026, 0.051), 2: (0.059, 0.093), 4: (0.017, 0.043), 5: (0.019, 0.055)}[typ])
    widths = lens * V(*{1: (0.189, 0.343), 2: (0.23, 0.451), 4: (0.085, 0.181), 5: (0.146, 0.311)}[typ])
    widths *= 0.133 + 0.867 * open0
    pal = {
        1: [
            [0.027, 0.048, 0.012],
            [0.074, 0.121, 0.028],
            [0.182, 0.217, 0.082],
            [0.302, 0.326, 0.159],
            [0.484, 0.449, 0.257],
        ],
        2: [
            [0.028, 0.039, 0.011],
            [0.055, 0.086, 0.017],
            [0.122, 0.172, 0.034],
            [0.188, 0.251, 0.065],
            [0.316, 0.325, 0.111],
        ],
        4: [
            [0.005, 0.016, 0.004],
            [0.027, 0.052, 0.006],
            [0.068, 0.11, 0.011],
            [0.158, 0.175, 0.036],
            [0.174, 0.143, 0.036],
        ],
        5: [
            [0.028, 0.071, 0.017],
            [0.134, 0.189, 0.05],
            [0.221, 0.261, 0.106],
            [0.346, 0.346, 0.145],
            [0.46, 0.404, 0.223],
        ],
    }[typ]
    choice = U(0, 1)
    hue = rng.random(56)[group]
    tone = (
        (0.118 if typ in [1, 5] else 0.003)
        + 0.263 * choice[each]
        + 0.558 * hue[each]
        + 0.14 * V(0, 1)
        + 0.278 * (u0 - 0.546)
    )
    clr = colorpick(rng, pal, tone) * V(0.739, 1.286)[:, None]
    leafplates(
        short + " / 叶片",
        rng,
        A,
        dirn,
        cross,
        lens,
        widths,
        clr,
        {1: 0, 2: 1, 4: 2, 5: 3}[typ],
        fold=0.24 if typ == 4 else 0.185,
    )


def fronds(f, sec):
    short = "远梢 · 羽叶蕨" if sec else "近端 · 羽叶蕨"
    n = 17 if sec else 32
    rng, s, b, root0, D, G, T, W, lean, phase, group, vol, velo, sway = place(
        f, n, 6391, sec, 3, stiff=0.86
    )

    def U(a, b):
        return rng.uniform(a, b, n)

    birth = maturity(f, sec, 3, s, phase)
    grow = step(-0.20, 1.0, birth)
    b = b * (0.046 + 0.954 * grow)
    m = 43
    t = np.linspace(0, 1, m)[None, :, None]
    ext = U(0.237, 0.442)
    ext[:5] = [0.386, 0.441, 0.508, 0.50, 0.403]
    if sec:
        ext[:5] = [0.378, 0.394, 0.577, 0.51, 0.407]
    # The leading fern stands proud and the outer rachis is turned downward.
    L = b * ext
    y = U(-0.55, 0.55)
    q = U(-1.0, 1.0)
    q[:5] = [-1.0, -0.71, 0.23, 0.66, 0.91]
    H = norm(norm(T * q[:, None] + W * y[:, None]) + 0.22 * lean)
    init = norm(G + 0.81 * Z + H * 0.21)
    end = norm(0.72 * H + G * 0.46 - 0.54 * Z + T * sway[:, None] * 0.24)
    curl = U(0.006, 0.14)[:, None, None] + (1.0 - sat(vol))[:, None, None] * 0.44
    direction = norm(
        init[:, None] * (1.0 - t)
        + end[:, None] * t
        + t**3 * lean[:, None] * 0.38
        - (Z + 0.1 * end[:, None]) * curl * (t**9) * 4.61
    )
    # Crozier unfurls from the base toward the tip, in the plane of the frond.
    bendaxis = norm(-T * y[:, None] + W * q[:, None])
    phi = 4.75 * sat((t - 0.22 - 0.58 * grow[:, None, None]) / 0.71) ** 2 * (1.0 - grow[:, None, None])
    direction = norm(
        direction * np.cos(phi)
        + np.cross(bendaxis[:, None], direction) * np.sin(phi)
        + bendaxis[:, None]
        * np.sum(direction * bendaxis[:, None], axis=2, keepdims=True)
        * (1.0 - np.cos(phi))
    )
    dpos = direction * L[:, None, None] / (m - 1)
    path = clamp_floor(root0[:, None] + np.cumsum(dpos, axis=1) - dpos[:, :1])
    radius = b[:, None] * (0.00332 - 0.00254 * t[:, :, 0])
    rc = skins(path, radius, N=6)
    clr = colorpick(rng, [[0.039, 0.07, 0.014], [0.125, 0.182, 0.05], [0.275, 0.252, 0.077]], U(0, 1))
    geo(
        short + " / 叶轴",
        rc,
        lambda: tube_faces(m, 6, n),
        stemmat,
        lambda: np.broadcast_to(clr[:, None, None], rc.shape),
    )
    # Pinnate leaves have a mild twist. Align their plane to each curved midrib.
    count = 38
    ia = np.repeat(np.arange(n), count)
    ii = np.tile(np.arange(count), n)
    sig = (-1.0) ** ii
    r = (ii // 2 + rng.uniform(0.0, 0.3, len(ii))) / (count // 2)
    val = (0.245 + 0.754 * r) * (m - 1)
    k = val.astype(int)
    A = mix(path[ia, k], path[ia, k + 1], (val - k)[:, None])
    ax = norm(path[ia, k + 1] - path[ia, k])
    v = norm(-T * y[:, None] + W * q[:, None])[ia]
    v = norm(v - np.sum(v * ax, axis=1)[:, None] * ax)
    v2 = np.cross(ax, v)
    wave = (0.17 * np.sin(r * 3.4 + phase[ia]) + r * 0.76 + U(-0.95, 0.56)[ia])[:, None]
    trans = v * np.cos(wave) + v2 * np.sin(wave)
    off = norm(
        trans * sig[:, None]
        + ax * (0.21 + 0.43 * r[:, None])
        + np.cross(ax, trans) * rng.uniform(-0.22, 0.31, (len(ia), 1))
    )
    width = norm(np.cross(np.cross(ax, trans), off))
    ln = (
        L[ia]
        * (0.033 + 0.101 * np.sin(np.pi * (r**0.77)) ** 0.87)
        * (1.0 - 0.29 * r)
        * rng.uniform(0.78, 1.235, len(ia))
    )
    ln *= 0.103 + 0.897 * step(0.1, 0.975, birth[ia] - 0.265 * r)
    w = ln * rng.uniform(0.148, 0.239, len(ia))
    tone = 0.69 * U(0.096, 0.97)[ia] + 0.35 * r + rng.uniform(-0.10, 0.081, len(ia))
    pal = [
        [0.018, 0.027, 0.006],
        [0.04, 0.064, 0.009],
        [0.074, 0.129, 0.022],
        [0.157, 0.224, 0.055],
        [0.243, 0.276, 0.079],
    ]
    leafplates(short + " / 羽片", rng, A, off, width, ln, w, colorpick(rng, pal, tone), kind=2, fold=0.23)


# Woody shoots are attached to separate forks. Each explodes into smaller
# laterals at different dates; the parent wood and the travelling layer remain.
# (fork index, fraction on fork, start frame, duration, final length,
#  principal direction, droop, number of side shoots, relative leaf size)
FLUSH = [
    (13, 0.84, 60, 34, 0.253, -0.33, 0.28, 0.96, 0.15, 3, 0.81),
    (0, 0.93, 74, 51, 0.286, -0.86, -0.08, 0.71, 0.43, 3, 0.91),
    (-1, 0.107, 82, 63, 0.223, -0.25, -0.72, 0.53, 0.37, 2, 0.77),
    (1, 0.86, 92, 48, 0.401, -0.39, 0.32, 0.87, 0.14, 4, 1.05),
    (3, 0.79, 109, 46, 0.317, -0.88, 0.20, 0.63, 0.29, 3, 0.94),
    (4, 0.76, 121, 53, 0.304, 0.34, -0.94, 0.46, 0.48, 3, 0.86),
    (-1, 0.351, 119, 39, 0.213, 0.61, 0.35, 0.74, 0.19, 2, 0.71),
    (5, 0.95, 130, 54, 0.385, -0.62, 0.12, 0.85, 0.17, 5, 0.97),
    (14, 0.85, 145, 47, 0.236, 0.35, 0.41, 0.67, 0.15, 3, 0.83),
    (6, 0.88, 156, 60, 0.251, 0.38, -0.6, 0.40, 0.64, 3, 0.69),
    (8, 0.70, 162, 56, 0.342, -0.25, 0.56, 0.98, 0.05, 3, 0.88),
    (9, 0.88, 176, 51, 0.268, -0.23, 0.12, 0.98, 0.24, 3, 0.91),
    (10, 0.75, 180, 54, 0.347, 0.74, 0.11, 0.78, 0.18, 4, 0.85),
    (12, 0.84, 184, 60, 0.247, 1.0, -0.21, 0.6, 0.42, 3, 0.81),
    (-1, 0.917, 191, 53, 0.238, 0.63, 0.31, 0.84, 0.26, 2, 0.73),
    (-1, 0.669, 196, 51, 0.326, 0.31, -0.68, 0.67, 0.48, 4, 0.81),
    (-1, 0.491, 204, 44, 0.248, -0.86, -0.46, 0.48, 0.62, 3, 0.72),
    (-1, 0.273, 217, 44, 0.413, 0.44, 0.07, 0.94, 0.19, 4, 0.96),
    (-1, 0.062, 225, 42, 0.254, -0.76, 0.29, 0.96, 0.14, 3, 0.86),
]


def leafy_wood(f):
    rng = np.random.default_rng(34243)
    cfg = np.array(FLUSH)
    n = len(cfg)

    def rand(a, b, N=n):
        return rng.uniform(a, b, N)

    origins = []
    for fork, q, *_ in FLUSH:
        track = trees[fork][0] if fork >= 0 else line
        origins.append(track[round(q * (len(track) - 1))])
    roots = np.array(origins)
    length = cfg[:, 4]
    bias = norm(cfg[:, 5:8])
    droop = cfg[:, 8]
    count = cfg[:, 9].astype(int)
    scale = cfg[:, 10]
    steps = 31
    u = np.linspace(0.0, 1.0, steps)[None, :, None]

    def ease(p):
        return step(0.0, 1.0, p) + 0.068 * np.sin((p - 1) * 7.4) * np.exp(
            -np.maximum(p - 1, 0.0) * 3.2
        ) * step(0.97, 1.19, p)

    def form(P, H, L, down, age, phase, is_side=False):
        M = len(P)
        N = norm(np.cross(H, rand(0.31, 0.64, M)[:, None] * X + Y * 0.21 + Z))
        B = norm(np.cross(N, H))
        growth = 0.001 + 0.999 * ease(age / 0.80)
        wind = 0.094 * np.sin((age - 0.53) * 7.7 + phase) * np.exp(
            -np.maximum(age - 0.66, 0.0) * 2.0
        ) + 0.013 * np.sin(0.22 * f + P[:, 0] * 9 + P[:, 1] * 3.0) * (1.0 - step(249, 277, f))
        p = u * growth[:, None, None]
        bend1 = (
            np.sin(p * 4.8 + phase[:, None, None]) * 0.117
            + np.sin(p * 13.1 + phase[:, None, None] * 4.21) * 0.069
        )
        bend2 = (
            np.cos(p * 7.2 + phase[:, None, None] * 1.5) * 0.144
            + np.sin(p * 17.6 + phase[:, None, None] * 1.175) * 0.049
        )
        direction = norm(
            H[:, None]
            + N[:, None] * (bend1 + p**2 * wind[:, None, None])
            + B[:, None] * bend2
            + (0.35 * (1.0 - p) ** 3 - p**2 * down[:, None, None] * 1.64) * Z
        )
        # Closed tips relax while new wood advances. The base never slides.
        direction = norm(
            direction + 0.33 * u**5 * (1.0 - step(0.45, 0.98, age))[:, None, None] * B[:, None]
        )
        s = (direction[:, 1:] + direction[:, :-1]) * 0.5 * (L * growth / (steps - 1))[:, None, None]
        return clamp_floor(
            P[:, None] + np.concatenate([np.zeros((M, 1, 3)), np.cumsum(s, axis=1)], axis=1)
        )

    # The travelling canopy feeds one fork after the next. Old tips fold as the
    # green passes and unfurl again on the return. A younger patch remains far away.
    axis = np.array(
        [
            0.165,
            0.091,
            0.107,
            0.298,
            0.344,
            0.448,
            0.351,
            0.564,
            0.62,
            0.735,
            0.813,
            0.869,
            0.875,
            0.946,
            0.917,
            0.669,
            0.491,
            0.273,
            0.062,
        ]
    )
    wave = crawl(f - 2.1 + 1.23 * np.sin(np.arange(n) * 5.77))
    width = curve(
        [
            (57, 0.065),
            (75, 0.242),
            (91, 0.224),
            (118, 0.249),
            (141, 0.262),
            (178, 0.245),
            (198, 0.263),
            (225, 0.278),
            (246, 0.267),
        ],
        f,
    )
    proximity = 1.0 - step(width * 0.45, width * 1.33, np.abs(axis - wave))
    near = step(52.0 + rand(3.0, 10.0) + axis * 7.0, 74.0 + axis * 8.0, f)
    a = 0.025 + 1.16 * near * proximity
    a *= 1.0 - 0.138 * step(81.0, 92.0, f) * step(105.0, 92.0, f)
    stay = (
        step(191.0 + 11 * axis + rand(-4.0, 4.0), 230.0 + axis * 9.0, f)
        * step(0.569, 0.766, axis)
        * step(0.996, 0.884, axis)
    )
    # New leaves just behind the leading edge never appear on the bare half early.
    age = np.maximum(a, stay * 1.13) + 0.028 * np.sin(np.arange(n) * 0.82) * step(56, 88, f)
    age += np.where(f < 190, 0.0, 0.15 * step(233, 265, f))
    length *= 0.85
    scale *= 0.938
    phase = rand(0, tau)
    main = form(roots, bias, length, droop, age, phase)

    def at(path, index, p):
        r = p * (steps - 1.0001)
        k = r.astype(int)
        a = path[index, k]
        b = path[index, k + 1]
        return mix(a, b, (r - k)[:, None]), norm(b - a)

    family = np.repeat(np.arange(n), count)
    h = len(family)
    rank = np.concatenate([np.arange(c) for c in count])
    q = 0.175 + 0.715 * (rank + rand(0.05, 0.75, h)) / count[family]
    base, ax = at(main, family, q)
    c1, c2 = orient(ax)
    # Opposing ranks introduce depth and asymmetry into each fork.
    phi = phase[family] + rank * 2.397 + rand(-0.41, 0.36, h)
    heading = norm(
        ax * rand(0.29, 0.94, h)[:, None]
        + np.sin(phi[:, None]) * c1
        + np.cos(phi[:, None]) * c2
        + Z * 0.32
    )
    newlen = length[family] * rand(0.34, 0.768, h) * (1.13 - 0.52 * q)
    ages = (age[family] - (0.072 + 0.53 * q + rand(-0.09, 0.065, h))) / rand(0.398, 0.654, h)
    side = form(base, heading, newlen, rand(0.049, 0.484, h), ages, phi, True)
    paths = np.vstack([main, side])
    allage = np.r_[age, ages]
    stem_id = np.r_[np.arange(n), family]
    sizes = np.r_[scale, scale[family] * rand(0.62, 0.94, h)]
    m = len(paths)
    primary = np.arange(m) < n
    thick = np.where(primary, rand(0.0051, 0.0084, m), rand(0.0021, 0.0043, m)) * sizes
    thick *= 0.0002 + 0.9998 * step(-0.057, 0.61, allage)
    scale0 = 1.0 - u[:, :, 0]
    r = (
        thick[:, None]
        * (0.15 + 0.85 * scale0**0.91)
        * (0.94 + 0.087 * np.sin(u[:, :, 0] * 31.0 + phase[stem_id, None]))
    )
    xyz = skins(paths, r, N=8)
    basal = colorpick(
        rng,
        [[0.074, 0.041, 0.012], [0.116, 0.094, 0.021], [0.147, 0.164, 0.036], [0.235, 0.224, 0.068]],
        rand(0, 0.73, m),
    )
    new = colorpick(
        rng, [[0.068, 0.122, 0.018], [0.166, 0.191, 0.042], [0.27, 0.248, 0.082]], rand(0.18, 0.97, m)
    )
    colors = mix(basal[:, None], new[:, None], u**0.69)
    geo(
        "新梢 · 木质侧枝",
        xyz,
        lambda: tube_faces(steps, 8, m),
        stemmat,
        lambda: np.broadcast_to(colors[:, :, None], xyz.shape),
    )
    # Leaves appear in a spiral, opening from their central fold.
    num = np.where(primary, 13, 9)
    idx = np.repeat(np.arange(m), num)
    l = len(idx)
    pair = np.concatenate([np.arange(j) for j in num])
    q = (pair + rand(0.16, 0.8, l)) / num[idx]
    q[pair == num[idx] - 1] = 0.994
    q = 0.217 + 0.777 * q
    A, tan0 = at(paths, idx, q)
    phi = rand(0.0, tau, m)[idx] + pair * 2.392 + rand(-0.14, 0.16, l)
    # Side vector anchored at the parent stem so unfolding has no frame-to-frame jumps.
    tx, ty = orient(tan0)
    outer = norm(tx * np.cos(phi)[:, None] + ty * np.sin(phi)[:, None])
    leaf_age = (allage[idx] - (0.109 + 0.617 * q + rand(-0.019, 0.025, l))) / rand(0.285, 0.492, l)
    bloom = step(-0.04, 0.937, leaf_age)
    young = step(-0.06, 0.618, leaf_age)
    pet_dir = norm(
        tan0 * (0.95 - 0.64 * bloom)[:, None] + outer * (0.22 + 0.77 * bloom)[:, None] + Z * 0.126
    )
    pal = np.array(
        [
            [0.041, 0.074, 0.011],
            [0.058, 0.097, 0.013],
            [0.088, 0.159, 0.022],
            [0.152, 0.212, 0.037],
            [0.278, 0.349, 0.096],
            [0.366, 0.356, 0.11],
        ]
    )
    light = rand(-0.003, 0.47, m)[idx] + rand(-0.15, 0.17, l) + 0.088 + 0.457 * q
    col = colorpick(rng, pal, light) * rand(0.79, 1.094, l)[:, None]
    sz = sizes[idx] * rand(0.81, 1.32, l) * (0.8 + 0.24 * np.sin(q * 2.88)) * (1.0 - 0.38 * q**6)
    dlen = sz * rand(0.012, 0.027, l) * (0.0001 + 0.9999 * young)
    tip = A + pet_dir * dlen[:, None]
    U = np.linspace(0, 1, 5)[None, :, None]
    pk = A[:, None] + (tip - A)[:, None] * U + Z * (0.12 * dlen)[:, None, None] * np.sin(np.pi * U)
    stems = skins(pk, (0.0015 * sz * (0.0001 + 0.9999 * young))[:, None] * (1.06 - 0.4 * U[:, :, 0]), N=5)
    geo(
        "新梢 · 叶柄",
        stems,
        lambda: tube_faces(5, 5, l),
        stemmat,
        lambda: np.broadcast_to((col[:, None, None] * 0.81), stems.shape),
    )
    fold = 0.05 + 0.95 * bloom
    flick = (
        np.sin(leaf_age * 6.04 + phi)
        * step(-0.17, 1.1, leaf_age)
        * np.exp(-2.9 * np.maximum(leaf_age - 0.7, 0))
    )
    end = norm(
        pet_dir
        + outer * (0.162 + 0.63 * bloom)[:, None]
        + Z * (rand(0.031, 0.477, l) - 0.25 * bloom + flick * 0.21)[:, None]
    )
    # Wind the blade about its petiole; most laminae settle toward the light.
    lateral = norm(np.cross(tan0, outer))
    spin = rand(-0.75, 0.78, l)
    across = norm(lateral + np.cross(end, lateral) * spin[:, None])
    acc = np.cross(Z, end)
    acc *= np.where(np.sum(acc * across, axis=1) > 0, 1.0, -1.0)[:, None]
    across = norm(0.67 * across + 0.74 * bloom[:, None] * acc)
    lens = sz * rand(0.066, 0.116, l) * (0.000031 + 0.999969 * step(-0.10, 0.78, leaf_age))
    wid = lens * rand(0.217, 0.392, l) * fold
    leafplates("新梢 · 舒展嫩叶", rng, tip, end, across, lens, wid, col, kind=4, fold=0.231)


def flora(f):
    showing.clear()
    if f > 52:
        if f >= 60:
            leafy_wood(f)
        for sec in [False, True]:
            if sec and f <= 190:
                continue
            carpet(f, sec)
            for typ in [4, 1, 2, 5]:
                branchlets(f, sec, typ)
            fronds(f, sec)
    for tag, obj in active_plants.items():
        if tag not in showing:
            obj.hide_render = True
            obj.hide_viewport = True


# The camera and grasp have real, subframe-evaluable transform animation.
# Blender uses a 1-based timeline while the footage indices begin at zero.
def bind():
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    for obj, track in ((cam, data["camera"]), (root, data["twig"])):
        obj.rotation_mode = "QUATERNION"
        past = None
        for f, k in enumerate(track):
            if obj == root and f > data["land"]:
                break
            a = lens_pose(f) if obj == cam else mat4(k)
            if obj == cam and "surface_lock" in data:
                for path in ("lens", "shift_x", "shift_y"):
                    cam.data.keyframe_insert(path, frame=f+1)
            rot = a.to_quaternion()
            if past is not None and rot.dot(past) < 0:
                rot.negate()
            past = rot.copy()
            obj.location = a.translation
            obj.rotation_quaternion = rot
            obj.keyframe_insert("location", frame=f + 1)
            obj.keyframe_insert("rotation_quaternion", frame=f + 1)
    for o in woodcol.objects:
        if o.type == "MESH":
            if entry > 0:
                o.hide_render = True
                o.keyframe_insert("hide_render", frame=1)
            o.hide_render = False
            o.keyframe_insert("hide_render", frame=entry + 1)
    root.scale = (scale0,) * 3
    sc.frame_set(data["land"] + 1)


bind()
# Stable texture-space on every face, including the instant a bud is born.
flora(247)
flora(42)


def pointcoords(obj):
    v = np.empty(len(obj.data.vertices) * 3, "f")
    obj.data.vertices.foreach_get("co", v)
    return v


def shutter(f):
    return float(
        np.interp(
            f,
            [14, 20, 24, 28, 35, 40, 42, 50, 78, 84, 101, 122, 142, 180, 193, 214, 237, 282],
            [
                0.37,
                0.41,
                0.34,
                0.32,
                0.29,
                0.31,
                0.31,
                0.30,
                0.29,
                0.278,
                0.262,
                0.266,
                0.26,
                0.275,
                0.273,
                0.263,
                0.273,
                0.294,
            ],
        )
    )


def optics(f):
    # Original sensor coverage and measured focus falloff. Distances use the scene's
    # 0.1 m scale. Motion blur includes the real hand-induced movement of the twig.
    d = cam.data.dof
    d.use_dof = bool(int(os.getenv("SPRING_LENS", "1")))
    d.aperture_fstop = float(os.getenv("SPRING_FSTOP", "5.3"))
    d.aperture_blades = 8
    d.aperture_rotation = 0.2
    d.focus_distance = max(
        0.1, -(cam.matrix_world.inverted() @ root.matrix_world @ Vector(line[len(line) // 2].tolist())).z
    )
    sc.render.use_motion_blur = bool(int(os.getenv("SPRING_BLUR", "1")))
    sc.render.motion_blur_shutter = shutter(f)


def poses(f, mb=True):
    for o in active_plants.values():
        if o.data.shape_keys:
            o.shape_key_clear()
    sc.frame_set(f + 1)
    position(f)
    b = beats[f]
    optics(b)
    if (
        b < 54
        or b >= 268
        or f < 1
        or f >= 282
        or not mb
        or not sc.render.use_motion_blur
        or not bool(int(os.getenv("SPRING_DEFORM", "1")))
    ):
        flora(b)
        bpy.context.view_layer.update()
        return
    # Sample the same roots and laminae on either side of the exposure.
    # A centered difference produces a velocity shape, evaluated by Cycles at
    # shutter time. Each leaf therefore has its own motion, including its shadow.
    flora(beats[f - 1])
    older = {k: pointcoords(o) for k, o in active_plants.items() if k in showing}
    flora(beats[f + 1])
    for k, o in active_plants.items():
        if k in showing and k in older:
            older[k] = (pointcoords(o) - older[k]) * 0.5
    flora(b)
    for k, o in active_plants.items():
        if k not in older or k not in showing:
            continue
        co = pointcoords(o)
        o.shape_key_add(name="当前几何", from_mix=False)
        vel = o.shape_key_add(name="快门行程", from_mix=False)
        vel.slider_min = -1.0
        vel.slider_max = 1.0
        vel.data.foreach_set("co", co + older[k])
        for step0 in (-1, 0, 1):
            vel.value = step0
            vel.keyframe_insert("value", frame=f + 1 + step0)
        vel.value = 0.0
        if hasattr(o, "cycles"):
            o.cycles.use_deform_motion = True
    sc.frame_set(f + 1)
    bpy.context.view_layer.update()


def split_catcher():
    # Let Cycles solve the light transfer on the paper independently of
    # the front RGBA coverage, retaining reflected green and warm bounce.
    vl = bpy.context.view_layer
    vl.cycles.use_pass_shadow_catcher = True
    vl.update_render_passes()
    sc.render.use_compositing = True
    if hasattr(sc, "compositing_node_group"):
        # Blender 5.x uses a compositor group with an explicit output socket.
        nt = bpy.data.node_groups.new("Spring · Cycles passes", "CompositorNodeTree")
        sc.compositing_node_group = nt
        nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        comp = nt.nodes.new("NodeGroupOutput")
    else:
        sc.use_nodes = True
        nt = sc.node_tree
        nt.nodes.clear()
        comp = nt.nodes.new("CompositorNodeComposite")
    layer = nt.nodes.new("CompositorNodeRLayers")
    layer.layer = vl.name
    print("LIGHT_LAYERS", [(x.name, x.enabled) for x in layer.outputs if x.enabled], flush=True)
    nt.links.new(layer.outputs["Image"], comp.inputs["Image"])
    sh = nt.nodes.new("CompositorNodeOutputFile")
    if hasattr(sh.format, "media_type"):
        sh.format.media_type = "IMAGE"
    sh.format.file_format = "OPEN_EXR"
    sh.format.color_depth = "16"
    sh.format.color_mode = "RGB"
    sh.format.exr_codec = "ZIP"
    if hasattr(sh, "file_output_items"):
        sh.file_name = "paper_####"
        sh.file_output_items.new("RGBA", "Shadow")
    else:
        sh.file_slots[0].path = "paper_####"
    nt.links.new(layer.outputs["Shadow Catcher"], sh.inputs[0])
    return sh


def exr_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if stream.read(4) != b"\x76\x2f\x31\x01":
            raise ValueError("Not an OpenEXR file: " + str(path))
        stream.seek(0)
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def complete(meta, path, shadowfile, settings):
    if not meta.is_file():
        return False
    try:
        old = json.loads(meta.read_text(encoding="utf8"))
    except (ValueError, UnicodeError):
        return False
    if not isinstance(old, dict):
        return False
    if old.get("signature") != signature or old.get("settings") != settings:
        raise ValueError("Pick a fresh pass folder for a new script, calibration or render settings")
    if old.get("frame") != int(path.stem) or old.get("engine") != "CYCLES":
        return False
    try:
        return (
            path.stat().st_size == old.get("nbytes")
            and shadowfile.stat().st_size == old.get("paper_bytes")
            and exr_hash(path) == old.get("sha256")
            and exr_hash(shadowfile) == old.get("paper_sha256")
        )
    except (OSError, ValueError):
        return False


def render_pair(collector, path, shadowfile):
    # A failed or interrupted call cannot leave a new EXR paired with an old shadow.
    if sc.render.engine != "CYCLES":
        raise RuntimeError("Cycles required")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix="." + path.stem + "-") as tmp:
        stage = Path(tmp)
        subject = stage / "subject.exr"
        sc.render.filepath = str(subject)
        if hasattr(collector, "directory"):
            collector.directory = str(stage) + os.sep
        else:
            collector.base_path = str(stage)
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result:
            raise InterruptedError("Cycles render cancelled")
        planes = [p for p in stage.rglob("*.exr") if p != subject]
        if (
            not subject.is_file()
            or len(planes) != 1
            or subject.stat().st_size < 1024
            or planes[0].stat().st_size < 300
        ):
            raise OSError("Missing or incomplete Cycles passes: " + str(list(stage.rglob("*"))))
        hashes = exr_hash(subject), exr_hash(planes[0])
        subject.replace(path)
        planes[0].replace(shadowfile)
        return hashes


def action():
    args = A[1:] or ["check"]
    if args[0] == "motioncheck":
        for f in [31, 41, 42, 53, 90, 100, 123, 167, 195, 245, 260, 280]:
            tm = time.time()
            poses(f)
            t = np.array(root.matrix_world)
            vee = []
            for k, o in active_plants.items():
                if k not in showing:
                    continue
                a = pointcoords(o).reshape(-1, 3)
                assert np.isfinite(a).all()
                if o.data.shape_keys:
                    b = pointcoords(o)
                    o.data.shape_keys.key_blocks[-1].data.foreach_get("co", b)
                    vee.append(np.linalg.norm((b.reshape(-1, 3) - a)[::71], axis=1).max())
            sc.frame_set(f + 1, subframe=0.15)
            print(
                "SHUTTER",
                f,
                "keyed",
                len(vee),
                "max",
                round(float(max(vee + [0.0])), 4),
                "grasp",
                round(float(abs(t - np.array(root.matrix_world)).max()), 5),
                "time",
                round(time.time() - tm, 3),
                flush=True,
            )
        return
    if args[0] == "check":
        for f in [25, 42, 72, 112, 176, 250]:
            position(f)
            if "flora" in globals():
                flora(beats[f])
            bpy.context.view_layer.update()
            print(
                "GEOMETRY",
                f,
                sum(len(o.data.vertices) for o in sc.objects if o.type == "MESH" and not o.hide_render),
                len(sc.objects),
                crop(f),
            )
        return
    if args[0] == "save":
        f = int(args[1])
        poses(f, False)
        sc.render.use_border = False
        sc.render.use_crop_to_border = False
        bpy.context.view_layer.update()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args[2]), compress=True)
        return
    if not args[0].isidentifier():
        raise ValueError("The pass folder must be a simple name")
    if not (len(args) > 3 and 1 <= int(args[1]) <= 4096 and int(args[2]) in [25, 50, 100]):
        raise ValueError("Need pass name, samples, percent and frame range")
    devices = hardware()
    hw, active = next(devices)
    out = D / args[0]
    out.mkdir(exist_ok=True)
    sc.cycles.samples = int(args[1])
    sc.render.resolution_percentage = int(args[2])
    sc.cycles.adaptive_threshold = float(os.getenv("SPRING_NOISE", ".011"))
    sc.cycles.adaptive_min_samples = min(int(args[1]), int(os.getenv("SPRING_MIN", "12")))
    if hasattr(sc.cycles, "denoiser"):
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = hw != "CPU"
    if hasattr(sc.cycles, "denoising_input_passes"):
        sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    collector = split_catcher()
    settings = dict(
        samples=sc.cycles.samples,
        pct=sc.render.resolution_percentage,
        threshold=sc.cycles.adaptive_threshold,
        minimum=sc.cycles.adaptive_min_samples,
        lens=int(os.getenv("SPRING_LENS", "1")),
        fstop=float(os.getenv("SPRING_FSTOP", "5.3")),
        blur=int(os.getenv("SPRING_BLUR", "1")),
        deform=int(os.getenv("SPRING_DEFORM", "1")),
    )
    frames = []
    for j in args[3:]:
        if "-" in j:
            a = list(map(int, j.split("-")))
            frames.extend(range(a[0], a[1] + 1, a[2] if len(a) > 2 else 1))
        else:
            frames.append(int(j))
    if not frames or not all(0 <= x < 283 for x in frames):
        raise ValueError("Invalid frames")
    for f in frames:
        if (out / "PAUSE").exists():
            print("SPRING_PAUSED", f, flush=True)
            break
        path = out / ("%03d.exr" % f)
        meta = path.with_suffix(".json")
        shadowfile = out / ("%03d.paper.exr" % f)
        if complete(meta, path, shadowfile, settings):
            print("SPRING_VERIFIED", f, flush=True)
            continue
        last = time.time()
        poses(f)
        bb = crop(f)
        set_crop(bb)
        bpy.context.view_layer.update()
        meshes = [
            o.data
            for o in sc.objects
            if o.type == "MESH" and not o.hide_render and not o.is_shadow_catcher
        ]
        geo_info = dict(
            plant_groups=len(showing),
            meshes=len(meshes),
            vertices=sum(len(m.vertices) for m in meshes),
            polygons=sum(len(m.polygons) for m in meshes),
        )
        if f >= entry and not geo_info["polygons"]:
            raise RuntimeError("Missing branch geometry")
        r = sc.render
        width = r.resolution_x * r.resolution_percentage // 100
        height = r.resolution_y * r.resolution_percentage // 100
        while True:
            print(
                "SPRING_RENDER",
                f,
                r.engine,
                hw,
                active,
                width,
                height,
                "samples",
                sc.cycles.samples,
                geo_info,
                flush=True,
            )
            try:
                digest, paper_digest = render_pair(collector, path, shadowfile)
                break
            except RuntimeError as ex:
                if "denois" in str(ex).lower() and getattr(sc.cycles, "denoising_use_gpu", False):
                    print("USE_CPU_DENOISER", flush=True)
                    sc.cycles.denoising_use_gpu = False
                    continue
                if (
                    hw == "CPU"
                    or (os.getenv("SPRING_DEVICE", "AUTO").strip().upper() or "AUTO") != "AUTO"
                ):
                    raise
                print("SPRING_DEVICE_FAILED", hw, str(ex), flush=True)
                sc.render.use_persistent_data = False
                hw, active = next(devices)
                if hasattr(sc.cycles, "denoising_use_gpu"):
                    sc.cycles.denoising_use_gpu = hw != "CPU"
                sc.render.use_persistent_data = True
        dt = time.time() - last
        info = dict(
            frame=f,
            signature=signature,
            motion=beats[f],
            crop=bb,
            width=width,
            height=height,
            pct=r.resolution_percentage,
            seconds=round(dt, 2),
            engine=r.engine,
            device=hw,
            hardware=active,
            gpu=sc.get("runtime_gpu", ""),
            settings=settings,
            geometry=geo_info,
            samples=sc.cycles.samples,
            adaptive=bool(sc.cycles.use_adaptive_sampling),
            threshold=sc.cycles.adaptive_threshold,
            denoiser=sc.cycles.denoiser,
            denoising_gpu=bool(getattr(sc.cycles, "denoising_use_gpu", False)),
            blender=bpy.app.version_string,
            nbytes=path.stat().st_size,
            paper_bytes=shadowfile.stat().st_size,
            sha256=digest,
            paper_sha256=paper_digest,
        )
        pending = meta.with_suffix(".json.part")
        pending.write_text(json.dumps(info), encoding="utf8")
        pending.replace(meta)
        print("SPRING_FILE", info, flush=True)
        with (out / "timing.jsonl").open("a", encoding="utf8") as of:
            of.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    action()

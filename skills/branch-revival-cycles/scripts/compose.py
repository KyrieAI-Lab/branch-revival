"""Linear-light integration of transparent, scene-linear Cycles passes into the actual phone plate."""

import json
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
from pathlib import Path

import cv2
import numpy as np

C = None
ORIGINAL = None

cal = {}
cv2.setNumThreads(3)
EXR_CV = any(
    "OpenEXR:" in s and not s.strip().endswith("NO") for s in cv2.getBuildInformation().splitlines()
)


def read(p, flags=1):
    if str(p).lower().endswith(".exr") and not EXR_CV:
        import OpenEXR

        with OpenEXR.File(str(p), separate_channels=True) as src:
            ch = src.channels()
            return np.dstack([ch[c].pixels for c in ("B", "G", "R", "A") if c in ch]).astype("f")
    # Read the ASCII pass name relative to the work directory. Some OpenCV
    # builds cannot use Unicode temp paths when decoding an EXR from memory.
    path = Path(p)
    if path.is_relative_to(Path.cwd()):
        a = cv2.imread(str(path.relative_to(Path.cwd())), flags)
    else:
        a = cv2.imdecode(np.fromfile(str(p), np.uint8), flags)
    if a is None:
        raise ValueError(p)
    return a


def env(key, d):
    return float(os.getenv("SC_" + key, str(d)))


def mix(a, b, t):
    return a + (b - a) * t


def linear(s):
    return np.where(s < 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def display(l):
    return np.where(l < 0.0031308, 12.92 * l, 1.055 * (np.maximum(l, 0) ** (1.0 / 2.4)) - 0.055)


def sat(v):
    return np.clip(v, 0.0, 1.0)


def ss(a, b, v):
    t = sat((v - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def blur(a, s):
    if s < 0.21:
        return a
    if s > 10:
        fac = int(np.ceil(s / 9))
        return cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(
                    a,
                    (max(1, a.shape[1] // fac), max(1, a.shape[0] // fac)),
                    interpolation=cv2.INTER_AREA,
                ),
                (0, 0),
                s / fac,
            ),
            (a.shape[1], a.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return cv2.GaussianBlur(a, (0, 0), s)


def handmatte(p, f, k, x0=0, y0=0):
    mask = np.zeros(p.shape[:2], np.float32)
    mode = cal.get("occlusion", "none")
    if mode == "none":
        return mask
    maskfile = C / "mask" / ("%03d.png" % f)
    if maskfile.exists():
        mat = read(maskfile, cv2.IMREAD_GRAYSCALE)
        full = (
            cv2.resize(mat, (round(960 * k), round(540 * k)), interpolation=cv2.INTER_LINEAR).astype(
                "f"
            )
            / 255.0
        )
        return full[
            round(y0 * k) : round(y0 * k) + p.shape[0], round(x0 * k) : round(x0 * k) + p.shape[1]
        ]
    if mode == "custom":
        return mask
    if mode not in ("left", "right"):
        raise ValueError("Check occlusion mode")
    if "hands" in cal and not any(a - 2 <= f <= b + 2 for a, b in cal["hands"]):
        return mask
    f = cal.get("motion", range(283))[f]
    yy, xx = np.ogrid[: p.shape[0], : p.shape[1]]
    xx = xx.astype("f") / k + x0
    yy = yy.astype("f") / k + y0
    r, g, b = cv2.split(p.astype("f"))
    diff = r - b
    # Reject neutral whites and slightly ochre patches on the desk.
    coverage = ss(50.0, 116.0, r) * ss(5.0, 21.0, r - g)
    key = ss(17.5, 71.0, diff) * (0.23 + 0.77 * coverage)
    key = np.maximum(key, ss(17.0, 60.0, r - g) * ss(52.0, 119.0, r))
    # The exposed edge is still 40% paper when R-B reaches 60 code values.
    # Use a plateau sampled just inside the fingers, rather than a hard chroma key.
    d0 = max(1, int(round(8.5 * k)))
    peak = cv2.dilate(diff, np.ones((2 * d0 + 1, 2 * d0 + 1), np.uint8))
    peak = blur(peak, k * 1.6)
    near = ss(56.0, 95.0, peak)
    edge = sat((diff - 11.5) / np.clip(peak - 15.0, 66.0, 94.0))
    edge = mix(edge, ss(0.0, 1.0, edge), 0.30) * ss(9.0, 21.0, diff)
    edge = np.maximum(edge, 0.965 * ss(5.0, 85.0, r - g))
    physical = mix(key, edge, near * ss(49.0, 110.0, r))
    key = np.maximum(physical, ss(89.0, 99.0, diff))
    if ORIGINAL is not None and not cal.get("moving"):
        x, y = round(x0 * k), round(y0 * k)
        crop = ORIGINAL[y : y + p.shape[0], x : x + p.shape[1], ::-1]
        diff0 = np.max(cv2.absdiff(crop.copy(), p), axis=2)
        key *= ss(6.0, 31.0, blur(diff0.astype("f"), k * 0.85))
        if cal.get("warm"):
            from measure import warm_skin

            m = warm_skin(p[:, :, ::-1].copy(), crop[:, :, ::-1].copy())
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8"))
            edge = blur(m.astype("f"), max(0.62, k * 0.86))
            key = np.maximum(edge * 0.99, key * ss(0.015, 0.42, edge))
    key *= ss(727.0, 650.0, xx if mode == "left" else 960.0 - xx) * ss(570.0, 531.0, yy)
    if f >= 80:
        key *= ss(34.0, 79.0, yy)
    if f < 40:
        key *= ss(46, 83, r)
    # Fingernail folds and creases surrounded by skin are opaque. They must not
    # leak a dark twig when a thumb quickly passes across the landing point.
    inside = cv2.distanceTransform(np.uint8(key > 0.43), cv2.DIST_L2, 5) / k
    inner = ss(1.95 if f <= 45 else 2.7, 5.15 if f <= 45 else 7.5, inside)
    key = mix(key, np.maximum(key, inner), 0.993)
    return sat(blur(key, 0.55 * k))


def finger_layers(hand, sample, xx, yy, right):
    """Put the branch in front of the index and behind the near thumb."""
    x, y = xx / 1.5, yy / 1.5
    cx = 639 - x if right else x
    dx = (sample["x"] - x) if right else (x - sample["x"])
    dy = y - sample["y"]
    t = np.float32(sample["span"])
    xp, yp = np.asarray(sample["edge"], "f").T
    line = np.interp(x, xp, yp).astype("f")
    # A crease in the thumb can masquerade as another gap. The inner side
    # of the thumb cannot drop a full pad thickness behind that crease.
    cap = sample["y"] + sample["half_gap"] + 0.19 * np.minimum(0.0, dx)
    line = mix(
        line, np.minimum(line, np.maximum(cap, sample["y"] - 0.08 * t)), ss(0.16 * t, -0.24 * t, dx)
    )
    feather = max(1.1, 0.052 * t)
    thumb = ss(-feather, feather, y - line)
    zone = ss(-1.07 * t, -0.58 * t, dx) * ss(1.17 * t, 0.62 * t, dx)
    zone = zone * ss(-1.56 * t, -0.9 * t, dy) * ss(t, 0.67 * t, dy)
    # A book or a wooden surface can have the same hue as the hand.
    edge = ss(sample["reach"] + 0.47 * t, sample["reach"] + 0.13 * t, cx)
    front = mix(hand, thumb, zone * ss(0.42 * t, 0.15 * t, y - line)) * edge
    front = np.maximum(front, hand * edge * ss(0.0, 1.6, dy) * ss(0.0, -0.45 * t, dx))
    rear = hand * zone * ss(0.0, feather * 2.0, line - y)
    return sat(front), rear


def layered(im, rgba0, info, options):
    f = info["frame"]
    k = im.shape[1] / 960.0
    x0, y0, x1, y1 = info["crop"]
    X, Y = int(round(x0 * k)), int(round(y0 * k))
    W, H = int(round(x1 * k)) - X, int(round(y1 * k)) - Y
    paper = read(Path(info["_paper_path"]), cv2.IMREAD_UNCHANGED)[:, :, ::-1].copy()
    assert paper.shape[:2] == rgba0.shape[:2] and np.isfinite(paper).all()
    if rgba0.shape[:2] != (H, W):
        ik = 4.0 * info["pct"] / 100
        if max(abs(rgba0.shape[0] - (y1 - y0) * ik), abs(rgba0.shape[1] - (x1 - x0) * ik)) > 2.1:
            raise RuntimeError((rgba0.shape, info["crop"]))
        filt = cv2.INTER_AREA if k < ik else cv2.INTER_CUBIC
        paper = cv2.resize(paper, (W, H), interpolation=filt)
        rgba0 = cv2.resize(rgba0, (W, H), interpolation=filt)
    frame = im[Y : Y + H, X : X + W, ::-1].copy()
    raw = frame.astype("f") * (1.0 / 255)
    hand = handmatte(frame, f, k, x0, y0)
    source_frame = f
    f = cal.get("motion", range(283))[source_frame]
    if options.get("nohand"):
        hand.fill(0.0)
    alpha = sat(rgba0[:, :, 3])
    film = np.maximum(rgba0[:, :, :3], 0) / np.maximum(0.0002, alpha[:, :, None])
    del rgba0
    yy, xx = np.ogrid[:H, :W]
    xx = xx.astype("f") / k + x0
    yy = yy.astype("f") / k + y0
    # Only taper artificial render borders. A real frame edge may intersect
    # the wood and its contact shadow during the camera turn.
    edge = ss(0.0, 29.0, np.minimum(xx - x0 + 32 * (x0 == 0), x1 - xx + 32 * (x1 == 960)))
    edge = edge * ss(0.0, 29.0, np.minimum(yy - y0 + 32 * (y0 == 0), y1 - yy + 32 * (y1 == 540)))
    rear = None
    grip = cal.get("grip", {}).get(str(source_frame))
    if (
        grip
        and not options.get("nohand")
        and not (C / "mask" / ("%03d.png" % source_frame)).exists()
    ):
        hand, rear = finger_layers(hand, grip, xx, yy, cal["occlusion"] == "right")
    # A shadow catcher measures light transferred onto the paper. Estimate its
    # continuation a fraction of a photosite behind the real foreground edges.
    valid = 1.0 - ss(0.14, 0.94, alpha)
    sigma = 0.87 * k
    intr = blur(paper * valid[:, :, None], sigma)
    conf = blur(valid, sigma)
    mid = intr / np.maximum(0.001, conf[:, :, None])
    paper = mix(paper, mid, (ss(0.005, 0.12, conf) * ss(0.016, 0.61, alpha))[:, :, None])
    shade = 1.0 - np.clip(paper, 0.003, 1.13)
    del intr, mid, conf, valid
    weight = ss(0.0026, 0.047, np.abs(np.mean(shade, 2)))
    # Preserve green reflected light in the shadows and soft warm spill on white.
    shade = mix(shade, np.mean(shade, 2, keepdims=True), env("GRAYSHADOW", 0.30))
    shade *= (weight * edge)[:, :, None]
    if f < 42 and not cal.get("placed"):
        left, right = cal["support"][source_frame][:2]
        line = left[1] + (right[1] - left[1]) * (xx - left[0]) / max(1.0, right[0] - left[0])
        shade *= (
            ss(line - 9.0, line + 15.0, yy)
            * np.interp(f, [14, 17, 22, 28, 36, 41], [0.0, 0.03, 0.55, 0.84, 0.97, 1.0])
        )[:, :, None]
    if options.get("noshadow"):
        shade.fill(0)
    if rear is not None:
        shade *= (1.0 - np.maximum(rear, 0.52 * blur(hand, 9.0 * k)))[:, :, None]
    # Filmic response of the measured phone plate and the warm office white balance.
    ambient = np.float32(
        np.interp(f, [0, 60, 135, 198, 246, 282], [1.0, 1.0, 0.989, 0.967, 0.961, 0.96])
    )
    m = np.maximum(0.008, film.max(axis=2))
    veg = ss(-0.017, 0.095, (film[:, :, 1] - 0.997 * film[:, :, 0]) / m)
    tint = np.float32([env("RED", 1.018), env("GREEN", 1.006), env("BLUE", 1.023)])
    hue = (
        film
        * (tint * env("GAIN", 2.02) * ambient * float(cal.get("exposure_gain", 1.0)))
        * (1.0 + veg * env("LEAF", 0.49))[:, :, None]
    )
    del film, m
    on = float(np.interp(f, [14, 19, 21, 43, 46, 52], [0.0, 0.33, 1.0, 1.0, 0.6, 0.0]))
    if np.max(hand) > 0.015:
        restored = unscreen(raw, k, f, x0, y0, hand)
        bg = mix(raw, restored, ss(0.012, 0.315, hand)[:, :, None])
        del restored
        if on > 0.001:
            near = blur(hand, 10.5 * k)
            tight = blur(hand, 2.42 * k)
            if rear is not None:
                near = sat(near + 0.44 * blur(rear, 7 * k))
            hue *= 1.0 - (on * (0.28 * near + 0.34 * tight))[:, :, None] * np.float32(
                [0.76, 0.91, 1.01]
            )
            hue += np.float32([0.007, 0.002, 0.001]) * (near * on)[:, :, None]
        elif cal.get("approach") and source_frame >= cal["beats"]["near"]:
            # The open hand intercepts only a soft fraction of the front fill light.
            hue *= 1.0 - (blur(hand, 15 * k) * 0.156)[:, :, None] * np.float32([0.6, 0.89, 1.0])
    else:
        bg = raw
    # Light lime on the tips, olive at the root, delicate green spill under the leaves.
    v = ss(-0.012, 0.19, (hue[:, :, 1] - hue[:, :, 0]) / np.maximum(hue.max(2), 0.016))
    hue *= 1.0 + v[:, :, None] * np.float32([0.041, 0.124, -0.023])
    hue *= 1.0 + (v * ss(0.02, 0.29, hue[:, :, 1]))[:, :, None] * np.float32([0.146, 0.109, 0.012])
    hue = np.minimum(hue, 0.62) + 0.41 * (1.0 - np.exp(-np.maximum(0, hue - 0.62) / 0.41))
    lum = hue[:, :, 0] * 0.2126 + hue[:, :, 1] * 0.7152 + hue[:, :, 2] * 0.0722
    hue = mix(hue, lum[:, :, None], env("DESAT", 0.095))
    # Keep the bark fissures and the occluded base of each frond distinct.
    hue = hue * np.power(np.maximum(0.04, lum / 0.104), env("CONTRAST", 0.069))[:, :, None]
    hue += env("TOE", 0.0039) * (1.0 - sat(hue)) * np.float32([1.05, 0.97, 1.06])
    bg_lin = linear(bg)
    # Apply each pass once, in scene-linear color, before the lens PSF and grading.
    close = ss(0.56, 0.92, shade.mean(2))
    softpow = env("SHADE", 0.922) + env("DARKCONTACT", 0.306) * close
    light = np.maximum(0.004, 1.0 - shade) ** softpow[:, :, None]
    light *= 1.0 + np.clip(shade[:, :, 1:2], 0.0, 0.85) * np.float32([0.061, 0.028, -0.005])
    transmission = light * (1.0 - alpha)[:, :, None]
    surface = hue * alpha[:, :, None]
    layer = surface + transmission * bg_lin
    del light, transmission, surface, hue
    softness = env("FOOTPRINT", 0.302) * k
    if f <= 58 and not cal.get("placed"):
        softness += k * 0.116 * (1.0 - ss(48, 58, f))
    if f < 42 and not cal.get("placed"):
        softness += k * float(
            np.interp(f, [15, 22, 32, 36, 39, 42], [0.99, 0.83, 0.56, 0.43, 0.16, 0.015])
        )
    # Keep the camera's original texture and edge spread on unobstructed surfaces.
    lg = blur(layer, softness)
    w = ss(0.005, 0.94, blur(alpha, 0.47 * k))
    layer = mix(layer, lg, ss(0.0, 0.16, blur(alpha, 0.78 * k))[:, :, None])
    del lg
    comp = display(layer)
    detail = comp - blur(comp, 0.73 * k)
    comp += np.clip(detail, -0.139, 0.139) * (env("SHARP", 0.112) * w)[:, :, None]
    result = raw + (comp - bg) * (1.0 - hand)[:, :, None]
    if on > 0.001:
        touching = blur(alpha * (1.0 - hand), 3.65 * k) * hand
        result *= 1.0 - (0.25 * on * touching)[:, :, None]
    if rear is not None:
        shadow = (0.42 * blur(alpha, 2.9 * k) + 0.22 * blur(alpha, 6.6 * k)) * (1.0 - alpha) * rear
        result *= 1.0 - shadow[:, :, None] * np.float32([0.84, 0.96, 1.0])
    if not options.get("nonoise"):
        rng = np.random.default_rng(source_frame + 91217)
        tex = blur(rng.standard_normal(size=(H, W), dtype=np.float32), max(0.4, 0.184 * k))
        tex += blur(rng.standard_normal(size=(H, W), dtype=np.float32), max(0.4, 0.67 * k)) * 1.13
        result += (tex * w * (1.0 - hand) * env("GRAIN", 1.54) / 255)[:, :, None]
    if options.get("return_mattes"):
        return result, alpha, shade.mean(axis=2), hand
    product = im.copy()
    product[Y : Y + H, X : X + W] = np.uint8(np.rint(sat(result) * 255))[:, :, ::-1]
    return product


def get_rgba(src, f):
    folder = C / src
    meta = json.loads((folder / ("%03d.json" % f)).read_text())
    a = read(folder / ("%03d.exr" % f), cv2.IMREAD_UNCHANGED)
    assert a.ndim == 3 and a.shape[2] == 4 and np.all(np.isfinite(a)), f
    if meta.get("paper_bytes"):
        meta["_paper_path"] = str(folder / ("%03d.paper.exr" % f))
    return a[:, :, [2, 1, 0, 3]].copy(), meta


def unscreen(raw, k, f, x0, y0, hand):
    # Visible paper/laptop surrounding each open fingertip is a local clean plate.
    # Estimate it on the outer side of the defocus edge, including soft cast shade.
    unit = 4.8 if f <= 45 else (8.3 if f < 80 else 7.3)
    low = min(1.0, 0.84 / k)
    a = cv2.resize(raw, None, fx=low, fy=low, interpolation=cv2.INTER_AREA)
    g = cv2.resize(hand, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    weight = ss(0.17, 0.019, g)
    sigma = unit * k * low
    prem = blur(a * weight[:, :, None], sigma)
    norm = blur(weight, sigma)
    bg = prem / np.maximum(norm[:, :, None], 0.002)
    blend = ss(0.01, 0.18, norm)
    bg = mix(a, bg, blend[:, :, None])
    return cv2.resize(bg, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)


def integrate(im, rgbfilm, info, options=None):
    if not info.get("paper_bytes"):
        raise ValueError("Missing light-transfer pass")
    return layered(im, rgbfilm, info, options or {})

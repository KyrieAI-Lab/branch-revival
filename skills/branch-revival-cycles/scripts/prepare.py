"""Prepare a 30 fps desk shot. No network or cloud credentials required."""

import json

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

N = 283
A4 = np.array([[-1.485, 1.05, 0], [1.485, 1.05, 0], [1.485, -1.05, 0], [-1.485, -1.05, 0]], np.float64)
# A geometric construction plane for the mesh, independent of new footage.
CARD = np.array(
    [[190.04058, 154.7408], [750.59345, 128.64634], [931.63874, 398.41512], [36.09591, 441.73113]],
    dtype=np.float64,
)


def K(f):
    return np.array([[f, 0, 480], [0, f, 270], [0, 0, 1]], np.float64)


def solve(quad, f, plane=A4):
    a = np.array(quad, np.float64).reshape(4, 2)
    if not cv2.isContourConvex(a.astype("f")) or cv2.contourArea(a.astype("f"), oriented=True) < 8000:
        raise ValueError("The paper must run clockwise from the far left and be large enough to measure")
    flag, rv, tr = cv2.solvePnP(plane, a, K(f), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not flag:
        raise RuntimeError("Bad plane pose")
    r = cv2.Rodrigues(rv)[0]
    p = -r.T @ tr[:, 0]
    if p[2] <= 0:
        raise ValueError("Camera is below the desk. Check corner order.")
    residual = np.linalg.norm(cv2.projectPoints(plane, rv, tr, K(f), None)[0].reshape(4, 2) - a, axis=1)
    return p, r.T @ np.diag([1.0, -1.0, -1.0]), residual


def pack(p, r):
    return [*p.tolist(), *r.ravel().tolist()]


def floor(cam, point, z, f):
    p, r = cam
    ray = r @ np.array([(point[0] - 480) / f, (270 - point[1]) / f, -1.0])
    if ray[2] > -0.02:
        raise ValueError("Cannot intersect the desk plane")
    return p + (z - p[2]) / ray[2] * ray


def project(cam, v, f):
    p, r = cam
    q = (v - p) @ r
    return np.array([480 + q[0] / (-q[2]) * f, 270 + q[1] / q[2] * f])


def series(entries):
    pairs = sorted((float(i), np.asarray(v, float)) for i, v in entries.items())
    if len(pairs) == 1:
        return np.repeat(pairs[0][1][None], N, 0)
    keys = np.asarray([p[0] for p in pairs])
    a = np.asarray([p[1] for p in pairs])
    ts = np.clip(np.arange(N), keys[0], keys[-1])
    return PchipInterpolator(keys, a, axis=0)(ts)


def motion(cfg):
    # Time-warp the plant and the optics, never resample the user's gesture.
    b = cfg.get("beats", {})
    names = ("land", "near", "peek", "far", "settle")
    if set(b) - set(names):
        raise ValueError("Unknown beat. Choose land, near, peek, far or settle")
    default = [42, 84, 121, 175, 247]
    keys = [int(b.get(n, v)) for n, v in zip(names, default)]
    start = int(cfg.get("entry", 15))
    if cfg.get("placed", False):
        start = 0
    if start < 0 or start >= keys[0] or min(np.diff([0, *keys, N - 1])) < 7:
        raise ValueError(
            "Use increasing shot beats with at least 7 frames between events and entry before landing"
        )
    points = [(0, 0)]
    if start:
        points.append((start, 15))
    points += list(zip(keys, default)) + [(N - 1, N - 1)]
    x, y = zip(*points)
    warp = PchipInterpolator(x, y)(np.arange(N)).clip(0.0, N - 1)
    assert np.all(np.diff(warp) > 0.0)
    return keys[0], start, warp.tolist()


def trajectory(cfg):
    f = float(cfg.get("focal_px", 878.0))
    if not 350 < f < 2500:
        raise ValueError("focal_px refers to the 960-pixel-wide proxy")
    plane = A4 * np.array([cfg.get("width_mm", 297) / 297, cfg.get("depth_mm", 210) / 210, 1.0])
    paper = cfg["paper"]
    if not isinstance(paper, dict) or not paper:
        raise ValueError("A paper track is required")
    cal = solve(CARD, 878)
    base = cal[:2]
    pivot = floor(base, [375, 335], 0.048, 878)
    tip = floor(base, [774, 260], 0.0075, 878)
    if any(k not in range(N) for k in map(int, paper)):
        raise ValueError("Invalid paper frame")
    quads = series(paper)
    cameras = []
    errors = []
    for j, quad in enumerate(quads):
        p, r, err = solve(quad, f, plane)
        cameras.append((p, r))
        errors.append(err.max())
    print(
        "paper reprojection error on 960-wide proxy",
        np.round(np.percentile(errors, [50, 90, 100]), 2).tolist(),
    )
    # A single-pose mode is explicit. Otherwise animate the pinch.
    placed = cfg.get("placed", False)
    land, entry, clock = motion(cfg)
    cam = cameras[land]
    keys = cfg.get("pinch", {})
    if not placed and (len(keys) < 2 or str(land) not in keys):
        raise ValueError(
            f"Supply pinch keys through landing frame {land}, or set placed=true for a resting branch"
        )
    if not placed and (
        any(len(v) != 4 for v in keys.values())
        or min(map(int, keys)) > entry
        or max(map(int, keys)) != land
    ):
        raise ValueError(
            "The pinch track must start by entry and end at land, with x, y, lift in mm, tilt in degrees"
        )
    if not placed and np.max(np.abs(keys[str(land)][2:])) > 0.25:
        raise ValueError("The landing lift and angle must be zero")
    if cfg.get("occlusion", "none") not in ("left", "right", "none", "custom"):
        raise ValueError("Unrecognized occlusion mode")
    pinch = series(keys) if keys else None
    xy = np.array(cfg["contact"] if placed else keys[str(land)][:2])
    xy2 = np.array(cfg["tip"])
    scale = 1.0
    for i in range(5):
        fulcrum = floor(cam, xy, pivot[2] * scale, f)
        far = floor(cam, xy2, tip[2] * scale, f)
        d = (far - fulcrum)[:2]
        axis = (tip - pivot)[:2]
        scale = np.linalg.norm(d) / np.linalg.norm(axis)
        yaw = np.arctan2(d[1], d[0]) - np.arctan2(axis[1], axis[0])
    if not 0.25 < scale < 2.6:
        raise ValueError("Branch size is implausible. Confirm the contact, tip and paper positions.")
    q0 = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
    baseoffset = fulcrum - q0 @ (pivot * scale)
    # In the hand, solve the translation at the measured image position and height.
    # End rotation and height at the contact pose without sliding along the surface.
    twig = []
    for frame, (p, r) in enumerate(cameras):
        if not placed and frame < land:
            if len(pinch[frame]) != 4:
                raise ValueError("Each pinch key must be x,y,height_mm,tilt_degrees")
            x, y, lift, deg = pinch[frame]
            q = r @ Rotation.from_rotvec([0, 0, -np.deg2rad(deg)]).as_matrix() @ r.T @ q0
            center = floor((p, r), [x, y], pivot[2] * scale + max(0, lift) / 100, f)
            off = center - q @ (pivot * scale)
        elif not placed and frame < land + 10:
            b = 0.0116 * np.exp(-0.45 * (frame - land)) * np.sin((frame - land) * 1.56)
            q = Rotation.from_rotvec([-0.4 * b, -b, 0]).as_matrix() @ q0
            off = fulcrum - q @ (pivot * scale)
            off[2] += abs(b) * 0.53 * scale
        else:
            q = q0
            off = baseoffset
        twig.append(pack(off, q))
    px = np.asarray([project(cam, baseoffset + q0 @ (v * scale), f) for v in (pivot, tip)])
    err = np.linalg.norm(px - np.array([xy, xy2]), axis=1)
    if err.max() > 1.0:
        raise ValueError("Re-check branch endpoints and the ground plane")
    print("branch scale", round(scale, 4), "endpoint error", err.round(4).tolist())
    return dict(
        f=f,
        model_f=878.0,
        base=pack(*base),
        support=np.round(quads, 5).tolist(),
        camera=[pack(*c) for c in cameras],
        twig=twig,
        scale=scale,
        placed=placed,
        occlusion=cfg.get("occlusion", "none" if placed else "left"),
        land=land,
        show_frame=entry,
        motion=clock,
        residual=float(max(errors)),
    )


def dump(d, obj):
    q = d.with_suffix(".part")
    q.write_text(json.dumps(obj, ensure_ascii=False, indent=None), encoding="utf8")
    q.replace(d)

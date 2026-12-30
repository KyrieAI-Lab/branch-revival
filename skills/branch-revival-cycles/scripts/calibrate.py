"""Convert a 30 fps measure.analyze result into JSON marks for prepare.trajectory."""

import cv2
import numpy as np
from prepare import A4, N, solve
from scipy.optimize import minimize_scalar


def virtual_quad(contact, right, span=None, tilt=48.0):
    """Project a virtual desk patch in the 640-wide shot, TL/TR/BR/BL.

    The hand anchors the near third. Span is grip-to-tip in pixels, and tilt
    is the angle away from looking straight down. The patch may leave frame.
    """
    from measure import H, W

    x, y = map(float, contact)
    sign = -1 if right else 1
    length = W * 0.40 if span is None else float(span)
    if not np.isfinite([x, y, length, tilt]).all() or length <= 0:
        raise ValueError("落点、视角和枝条长度需要有效数值。")
    # Aim towards the clear middle band. Reserve space for the root behind
    # the fingers, the arch above the stem and the foliage at the far tip.
    slope = np.clip((H * 0.47 - y) / length, -0.34, 0.25)
    ahead = x if right else W - x
    room = min(
        (ahead - 12) / 1.12,
        (W - ahead - 8) / 0.26,
        (y - 8) / (0.42 + max(0, -slope)),
        (H - y - 8) / (0.18 + max(0, slope)),
    )
    length = max(80, min(length, room))

    # Columns are the two axes of the desk in OpenCV camera coordinates.
    # Solve yaw first and then depth so the projection hits both endpoints.
    angle = np.deg2rad(np.clip(tilt, 0, 65))
    axes = np.array([[1, 0], [0, -np.cos(angle)], [0, np.sin(angle)]])
    centered = np.array([x - W / 2, y - H / 2])
    f = 878 * W / 960
    tangent = f * axes[:2] - centered[:, None] * axes[2]
    aim = np.linalg.solve(tangent, [sign, slope])
    branch = np.array([sign * 2.97 * 0.545, 2.10 * 0.163])
    yaw = np.arctan2(aim[1], aim[0]) - np.arctan2(branch[1], branch[0])
    c, s = np.cos(yaw), np.sin(yaw)
    axes = axes @ [[c, -s], [s, c]]
    delta = axes @ branch
    depth = np.linalg.norm(f * delta[:2] - centered * delta[2]) / length - delta[2]
    anchor = np.r_[centered / f, 1.0] * depth
    origin = [-sign * 2.97 * 0.15, -2.10 * 0.22]
    corners = anchor + (A4[:, :2] - origin) @ axes.T
    return np.float32(corners[:, :2] * f / corners[:, 2:] + [W / 2, H / 2])


def _focal(paper, plane):
    # A single phone lens for the take. A focal length per frame causes visible
    # breathing, especially while one of the corners is out of view.
    sample = paper[np.linspace(0, len(paper) - 1, min(15, len(paper)), dtype=int)]

    def loss(f):
        errors = np.array([solve(q, f, plane)[2] for q in sample])
        return np.mean(np.square(errors))

    fit = minimize_scalar(loss, bounds=(351, 2499), method="bounded")
    # A frontal view of a plane has no usable focal-length constraint.
    if loss(878) - fit.fun < 0.0025:
        return 878.0
    return round(float(fit.x), 3)


def _beats(d):
    land = int(d["land"])
    if not 7 <= land <= N - 36:
        raise ValueError("落枝时刻离片头或片尾太近，请保留开场空桌和后续生长时间。")
    near = int(np.clip(d["near"], land + 7, N - 29))
    # The first group dodges the hand around plant time 96, then pauses at
    # 121 as the fingers withdraw. The distant shoot follows on the return.
    closest = int(np.clip(d["closest"], near + 5, near + 40))
    leave = next((b for a, b in d["segments"] if a == near), near)
    peek = min(max(closest + 25, int(leave)), near + 60, N - 22)
    settle = N - 1 - max(7, round((N - 1 - peek) * 35 / 161))
    far = int(np.clip(peek + round((settle - peek) * 54 / 126), peek + 7, settle - 7))
    return dict(land=land, near=near, peek=peek, far=far, settle=settle)


def _pinch(d, paper, tip, contact):
    from measure import UNIT, W, project

    first, land = int(d["first"]), int(d["land"])
    direction = -1 if d["right"] else 1
    trace = np.asarray(d["trace"], float) * (960 / W)
    # The thin tip enters before the fingers. Continue the measured approach
    # backwards only for this unobserved interval, starting outside the frame.
    velocity = (trace[min(first + 3, land)] - trace[first]) / min(3, land - first)
    distance = np.linalg.norm(tip - contact) * 1.55 + 55
    distance += trace[first, 0] if direction > 0 else 960 - trace[first, 0]
    speed = np.clip(velocity[0] * direction, 0, distance / 5)
    lead = min(first, int(np.clip(round(distance / (speed + 27)), 5, 13)))
    entry = first - lead
    for i in range(1, lead + 1):
        dx = speed * i + (distance - speed * lead) * (i / lead) ** 2
        trace[first - i] = [
            trace[first, 0] - direction * dx,
            max(0, trace[first, 1] - i * np.clip(velocity[1], 0, 12)),
        ]

    # Estimate lift from vertical travel relative to the moving paper. Depth
    # and wrist roll are priors, while every observed grip pixel stays fixed.
    uv = project(cv2.getPerspectiveTransform(paper[land], UNIT), [contact])[0]
    keys = {}
    for i in range(entry, land):
        M = cv2.getPerspectiveTransform(UNIT, paper[i])
        target, a, b = project(M, [uv, (0, uv[1]), (1, uv[1])])
        x, y = trace[i]
        rise = max(0, target[1] - y) * 110 / np.linalg.norm(b - a)
        lift = min(65.0, rise + 7 * min(1, (land - i) / (land - first)))
        tilt = direction * 0.24 * lift
        keys[str(i)] = [float(x), float(y), float(lift), float(tilt)]
    keys[str(land)] = [*contact.tolist(), 0, 0]
    return entry, keys


def make_marks(d):
    """Build editable marks in 960 x 540 pixels. Source indices are zero-based."""
    from measure import UNIT, W, project

    if len(d["quads"]) < N:
        raise ValueError(f"需要连续 {N} 帧，请补足视频开头或结尾。")
    paper = np.asarray(d["quads"][:N], np.float32) * (960 / W)
    surface = d.get("surface", "paper")
    depth = 210
    if surface == "book":
        # Only the aspect ratio is observable without a physical ruler.
        aspect = float(d["aspect"])
        if not np.isfinite(aspect) or aspect <= 0:
            raise ValueError("请检查书本的宽深比。")
        depth = 297 / aspect
    plane = A4 * [1, depth / 210, 1]
    beats = _beats(d)
    land = beats["land"]
    right, placed = bool(d["right"]), bool(d["rest"])
    contact = np.asarray(d["point"], float) * (960 / W)
    # measure.pos is already relative to the hand side. Mirror only the
    # endpoint in paper coordinates, preserving clockwise corners for PnP.
    u, v = d["pos"]
    end = min(0.935, u + 0.545)
    uv = [1 - end if right else end, max(0.21, v - 0.163)]
    tip = project(cv2.getPerspectiveTransform(UNIT, paper[land]), [uv])[0]
    support = range(N) if d["moving"] else [land]
    sample = paper if d["moving"] else paper[land : land + 1]
    marks = dict(
        focal_px=878.0 if surface == "desk" else _focal(sample, plane),
        width_mm=297,
        depth_mm=depth,
        paper={str(i): paper[i].tolist() for i in support},
        placed=placed,
        tip=tip.tolist(),
        occlusion="none" if placed else ("right" if right else "left"),
        beats=beats,
    )
    if placed:
        marks.update(entry=0, contact=contact.tolist())
    else:
        marks["entry"], marks["pinch"] = _pinch(d, paper, tip, contact)
    return marks

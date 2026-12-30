"""Find the four sides of a coloured desk mat, including clipped rectangles."""

import cv2
import numpy as np
from scipy.ndimage import median_filter


def _colour(frame):
    return cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0.95), cv2.COLOR_BGR2YCrCb)


def _sides(image, bounds):
    # Cluster around the centre patch in chroma space. Allow a much wider
    # variation in luminance for a raking light or the shadow of the hand.
    mask = cv2.inRange(image, *bounds)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}
    border = max(contours, key=cv2.contourArea)
    h, w = mask.shape
    if not 0.12 < cv2.contourArea(border) / (w * h) < 0.89:
        return {}
    hull = cv2.approxPolyDP(cv2.convexHull(border), 4.5, True)[:, 0].astype(float)
    p = border[:, 0].astype(float)
    # Never use the picture boundary as a physical edge.
    p = p[((p > 2) & (p < [w - 3, h - 3])).all(axis=1)]
    result = {}
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        v = b - a
        length = np.linalg.norm(v)
        if length < 36:
            continue
        horiz = abs(v[1]) < abs(v[0]) * 0.33
        side = (0 if v[0] > 0 else 2) if horiz else (1 if v[1] > 0 else 3)
        t = (p - a) @ v / (length * length)
        dist = abs((p - a) @ [v[1], -v[0]]) / length
        pts = p[(t > 0.045) & (t < 0.955) & (dist < 6)]
        if len(pts) < max(29, 0.52 * length):
            continue
        # Fit to real contour samples, not the rounded corners or a convex
        # hull spanning the empty space below a sleeve.
        dx, dy, x, y = cv2.fitLine(pts.astype("f"), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        good = np.abs((pts - [x, y]) @ [dy, -dx]) < 2.1
        if good.sum() < max(26, 0.48 * length):
            continue
        if horiz:
            if abs(dx) < 0.90:
                continue
            slope = dy / dx
            center = y + (w / 2 - x) * slope
        else:
            if abs(dy) < 0.34:
                continue
            slope = dx / dy
            center = x + (h / 2 - y) * slope
        if side not in result or good.sum() > result[side][2]:
            result[side] = (center, slope, good.sum())
    return result


def _interpolate(values):
    # Interpolate each *line* while a hand hides it. The other three can
    # continue moving independently through a change in perspective.
    t = np.arange(len(values))
    ok = np.isfinite(values[:, 0])
    if ok.mean() < 0.60:
        return None
    # A straight cuff may replace a side briefly and then disappear. Reject
    # such short, disconnected runs before interpolating through occlusions.
    ids = t[ok]
    jump = np.abs(np.diff(values[ok, :2], axis=0))
    elapsed = np.diff(ids)
    cuts = (jump[:, 0] > 10 * elapsed) | (jump[:, 1] > 0.16 * elapsed) | (elapsed > 3)
    for run in np.split(ids, np.flatnonzero(cuts) + 1):
        if len(run) < 8:
            ok[run] = False
    if ok.mean() < 0.55:
        return None
    for _ in range(2):
        track = np.column_stack([np.interp(t, t[ok], v[ok]) for v in values[:, :2].T])
        med = median_filter(track, size=(13, 1), mode="nearest")
        ok &= (np.abs(track - med) < [12, 0.15]).all(axis=1)
        if ok.mean() < 0.55:
            return None
    track = np.column_stack([np.interp(t, t[ok], v[ok]) for v in values[:, :2].T])
    return cv2.GaussianBlur(track, (1, 0), 2.0)


def follow(frames):
    """Return clockwise TL/TR/BR/BL corners in proxy pixels, or None."""
    if len(frames) < 8:
        return None
    h, w = frames[0].shape[:2]
    first = _colour(frames[0])
    patch = first[3 * h // 8 : 5 * h // 8 : 3, w // 3 : 2 * w // 3 : 3]
    center = np.median(patch.reshape(-1, 3), axis=0)
    bounds = None
    for tol in ([84, 12, 12], [48, 18, 18], [31, 10, 10]):
        candidate = np.maximum(center - tol, 0), np.minimum(center + tol, 255)
        if len(_sides(first, candidate)) == 4:
            bounds = candidate
            break
    if bounds is None:
        return None
    observations = np.full((len(frames), 4, 3), np.nan)
    for i, frame in enumerate(frames):
        for side, line in _sides(_colour(frame), bounds).items():
            observations[i, side] = line
    lines = []
    for side in range(4):
        track = _interpolate(observations[:, side])
        if track is None:
            return None
        intercept, slope = track.T
        if side % 2:
            coeff = [np.ones(len(frames)), -slope, slope * h / 2 - intercept]
        else:
            coeff = [-slope, np.ones(len(frames)), slope * w / 2 - intercept]
        lines.append(np.column_stack(coeff))
    lines = np.stack(lines, axis=1)
    p = np.cross(np.roll(lines, 1, axis=1), lines)
    if np.min(np.abs(p[:, :, 2])) < 0.25:
        return None
    q = np.float32(p[:, :, :2] / p[:, :, 2:])
    if any(
        not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) < 0.12 * w * h for quad in q
    ):
        return None
    return q

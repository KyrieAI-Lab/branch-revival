"""Tie both ground contacts and the shadow pass to the observed tabletop.

3D orientation and parallax come from the camera solve. A small residual
similarity follows the texture that a smoothed rectangle alone misses.
All stored transforms use the 960-pixel camera reference, not output pixels.
"""

import cv2
import numpy as np

from prepare import K, floor, project


def _map(points, H):
    zz = np.column_stack([points, np.ones(len(points))]) @ H.T
    return zz[:, :2] / zz[:, 2:]


def _camera(row):
    return np.asarray(row[:3]), np.asarray(row[3:]).reshape(3, 3)


def _plane(cam, focal):
    center, rotation = cam
    return (
        K(focal)
        @ np.diag([1.0, -1.0, -1.0])
        @ rotation.T
        @ np.column_stack([np.eye(3)[:, :2], -center])
    )


def _similarity(src, dst):
    a, b = src[1] - src[0]
    x, y = dst[1] - dst[0]
    mag = a * a + b * b
    if mag < 16:
        return np.eye(3)
    u, v = (a * x + b * y) / mag, (a * y - b * x) / mag
    M = np.array([[u, -v, 0.0], [v, u, 0.0], [0.0, 0.0, 1.0]])
    M[:2, 2] = dst[0] - M[:2, :2] @ src[0]
    return M


def _detail(img, quad, hands, side):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), "uint8")
    cv2.fillConvexPoly(mask, np.rint(quad).astype("int32"), 255)
    mask = cv2.erode(mask, np.ones((35, 35), "uint8"))
    mask[:14] = mask[-14:] = 0
    mask[:, :14] = mask[:, -14:] = 0
    if hands:
        # Avoid measuring skin, a sleeve, or a moving shadow as the surface.
        x = np.arange(w)[None, :]
        x = w - 1 - x if side == "right" else x
        cr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 1]
        raised = (cr.astype("f") > 141) & (x < w * 0.68)
        mask[cv2.dilate(raised.astype("uint8"), np.ones((23, 23), "uint8")) != 0] = 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 3.2)
    return cv2.addWeighted(gray, 3.5, smooth, -3.5, 127), mask


def _step(before, after, prior, anchors):
    a, mask = before
    b, dest = after
    h, w = a.shape
    # Uniform coverage prevents high-contrast text or a single corner from
    # determining both contacts. Forward/backward checks reject occlusions.
    grid = np.mgrid[22 : w - 22 : 27, 22 : h - 22 : 23].reshape(2, -1).T
    p = grid[mask[grid[:, 1], grid[:, 0]] > 0].astype("f")
    if len(p) < 30:
        return None
    # Repeated video frames on a textured desk are genuinely stationary.
    # A uniform sheet looks identical even when it moves. Use its edges.
    if not dest.any() or np.ptp(a[mask > 0]) < 2 or np.ptp(b[dest > 0]) < 2:
        return None
    if np.array_equal(a, b):
        return np.eye(3)
    pred = _map(p, prior).astype("f")
    opts = dict(
        winSize=(33, 33), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, criteria=(3, 18, 0.025)
    )
    q, good, _ = cv2.calcOpticalFlowPyrLK(a, b, p, pred.copy(), **opts)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), **opts)
    x, y = np.clip(np.rint(q).astype("i"), [0, 0], [w - 1, h - 1]).T
    norm = np.linalg.norm
    valid = (
        (good.ravel() > 0)
        & (ok.ravel() > 0)
        & (dest[y, x] > 0)
        & (norm(p - back, axis=1) < 0.92)
        & (norm(q - pred, axis=1) < w * 0.029)
    )
    if valid.sum() < 28:
        return None
    p, q = p[valid], q[valid]
    H, inliers = cv2.findHomography(p, q, cv2.RANSAC, 1.7)
    if H is None or not np.isfinite(H).all():
        return None
    keep = inliers.ravel() > 0
    if keep.sum() < max(0.53 * len(p), 25):
        return None
    if (np.ptp(p[keep], axis=0) < [w * 0.25, h * 0.19]).any():
        return None
    for _ in range(2):
        H, _ = cv2.findHomography(p[keep], q[keep], 0)
        if H is None or not np.isfinite(H).all():
            return None
        error = norm(_map(p, H) - q, axis=1)
        keep = error < max(0.72, np.median(error) * 2.3)
        if keep.sum() < 20:
            return None
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
    test = np.vstack([anchors, corners])
    delta = _map(test, H) - _map(test, prior)
    if not np.isfinite(delta).all() or norm(delta, axis=1).max() > w * 0.046:
        return None
    return H


def lock_contacts(cap, frames):
    n = len(cap["camera"])
    start = 0 if cap["placed"] else cap["land"]
    base = _camera(cap["base"])
    origin, orientation = _camera(cap["twig"][start])
    floor_points = []
    for u, v, z in [(314, 348, 0.029), (774, 260, 0.0075)]:
        xyz = origin + orientation @ (floor(base, [u, v], z, cap["model_f"]) * cap["scale"])
        xyz[2] = 0
        floor_points.append(xyz)
    out = np.repeat(np.eye(3)[None], n, axis=0)
    tracked, count = 0, 0
    last, last_model = None, None
    for i, img in enumerate(frames):
        count += 1
        if i < start:
            continue
        scale = img.shape[1] / 960.0
        cam = _camera(cap["camera"][i])
        model = np.diag([scale, scale, 1.0]) @ _plane(cam, cap["f"])
        contacts = np.array([project(cam, q, cap["f"]) for q in floor_points]) * scale
        occluded = any(a - 2 <= i <= b + 2 for a, b in cap["hands"])
        detail = _detail(img, np.array(cap["support"][i]) * scale, occluded, cap["occlusion"])
        if last is None:
            observed = contacts.copy()
        else:
            prior = model @ np.linalg.inv(last_model)
            H = _step(last, detail, prior, observed)
            if H is None:
                # A blank sheet offers no reliable interior texture. Keep the
                # pose from the edges and fade the previous residual smoothly.
                shift = (_map(observed, prior) - contacts) * 0.91
            else:
                tracked += 1
                shift = _map(observed, H) - contacts
            # Discard unstable extrapolation if one edge leaves the frame.
            limit = min(85.0 * scale, 0.16 * np.linalg.norm(contacts[1] - contacts[0]))
            shift = np.clip(shift, -limit, limit)
            mean = shift.mean(0)
            observed = contacts + mean + np.clip(shift - mean, -0.47 * limit, 0.47 * limit)
            out[i] = _similarity(contacts / scale, observed / scale)
        last, last_model = detail, model
    if count != n or not np.isfinite(out).all():
        raise ValueError("未能完整跟踪桌面，请检查素材。")
    cap["tracked_steps"] = tracked
    cap["surface_lock"] = out.tolist()

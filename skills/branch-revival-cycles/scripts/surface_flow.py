"""Follow a rectangular surface through a pan, even with a hidden corner."""

import cv2
import numpy as np


def _bands(frame, quad):
    # Look across each edge, well clear of corners. Retain chroma: white paper
    # against a light wood surface often has almost no luminance contrast.
    edges = np.roll(quad, -1, axis=0) - quad
    normals = edges[:, [1, 0]] * [-1, 1]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    t = np.linspace(0.07, 0.93, 64)[None, :, None]
    samples = quad[:, None] + edges[:, None] * t
    xy = samples[:, :, None] + normals[:, None, None] * np.arange(-17, 18)[:, None]
    strip = cv2.remap(frame, xy.astype("f").reshape(-1, 35, 2), None, cv2.INTER_LINEAR)
    return strip.reshape(4, -1, 35, 3).astype("f"), samples, normals, xy


def _lines(frame, quad, colors):
    strips, samples, normals, xy = _bands(frame, quad)
    outer, inner = colors
    change = inner - outer
    amp = np.linalg.norm(change, axis=1).clip(8, 62)
    axis = change / np.maximum(np.linalg.norm(change, axis=1, keepdims=True), 1)
    gradient = strips[:, :, 5:-1] - strips[:, :, 1:-5]
    strength = np.sum(gradient * axis[:, None, None], axis=-1)
    strength /= amp[:, None, None]
    # A passing finger may have stronger contrast but is a poor colour match.
    error = np.linalg.norm(strips[:, :, 6:] - inner[:, None, None], axis=-1)
    error += np.linalg.norm(strips[:, :, :-6] - outer[:, None, None], axis=-1)
    score = np.clip(strength, 0, 1.25) / (1 + (error / 110) ** 2)
    # A colour boundary on a mat or book must match both sides. Greyscale
    # edges need more latitude for shadows and variations in desk lighting.
    score *= (error < 80) | (np.ptp(change, axis=1)[:, None, None] < 50)
    # Prefer the inner contour when there are stacked sheets or a book spine.
    score *= np.exp(-np.square((np.arange(-14, 15) - 2.5) / 10))
    h, w = frame.shape[:2]
    x, y = np.moveaxis(xy[:, :, 3:-3], -1, 0)
    score *= (x > 3) & (x < w - 4) & (y > 3) & (y < h - 4)
    peak = np.argmax(score, axis=2)
    best = np.max(score, axis=2)
    lines = []
    for i, (points, normal) in enumerate(zip(samples, normals)):
        take = best[i] > 0.18
        if take.sum() < 16:
            continue
        p = points[take] + (peak[i, take, None] - 14) * normal
        dx, dy, x, y = cv2.fitLine(p.astype("f"), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        n = np.array([-dy, dx], float)
        inliers = np.abs((p - [x, y]) @ n) < 2.25
        if inliers.sum() < 15 or abs(normal @ n) < 0.985:
            continue
        span = np.linalg.norm(np.ptp(p[inliers], axis=0)) / np.linalg.norm(points[-1] - points[0])
        if span < 0.34:
            continue
        lines.append((i, n, n @ [x, y], min(1, span * 1.3)))
    return lines


def _fit(prior, lines, plane, K):
    # Solve the rigid pose against visible *lines*. The two ends of an
    # observed edge need not be visible. A weak prediction closes gaps when
    # there are just three sides in view.
    ok, rot, tr = cv2.solvePnP(plane, prior, K, None)
    if not ok:
        return prior
    pose = np.r_[rot.ravel(), tr.ravel()]
    A = np.zeros((2 * len(lines), 8))
    b = np.zeros(len(A))
    for j, (i, n, dot, weight) in enumerate(lines):
        for k in range(2):
            a = (i + k) % 4
            A[2 * j + k, 2 * a : 2 * a + 2] = n * weight
            b[2 * j + k] = dot * weight
    damping = 0.1 if len(lines) == 4 else (0.2 if len(lines) == 3 else 0.55)
    A = np.vstack([A, np.eye(8) * damping])
    b = np.r_[b, prior.ravel() * damping]
    for _ in range(4):
        current, jac = cv2.projectPoints(plane, pose[:3], pose[3:], K, None)
        update = np.linalg.lstsq(A @ jac[:, :6], b - A @ current.ravel(), rcond=None)[0]
        pose += update
        if np.linalg.norm(update) < 1e-5:
            break
    return cv2.projectPoints(plane, pose[:3], pose[3:], K, None)[0].reshape(4, 2)


def _lens(frames, coarse, colors, K, unit, ratio):
    # A single focal length from orthogonal, equally scaled plane axes.
    # Keep the lens prior if there is insufficient perspective or coverage.
    candidates = []
    source = unit * np.float32([ratio, 1])
    for i in range(0, len(frames), 8):
        quad = coarse[i]
        for _ in range(2):
            lines = _lines(frames[i], quad, colors)
            if len(lines) != 4:
                break
            sides = np.array([[*n, -offset] for _, n, offset, _ in lines])
            p = np.cross(np.roll(sides, 1, axis=0), sides)
            if np.min(abs(p[:, 2])) < 0.15:
                break
            quad = np.float32(p[:, :2] / p[:, 2:])
        else:
            if not cv2.isContourConvex(quad):
                continue
            H = cv2.getPerspectiveTransform(source, quad - np.float32(K[:2, 2]))
            x, y = H.T[:2]
            u = np.array([x[2] ** 2 - y[2] ** 2, 2 * x[2] * y[2]])
            v = np.array([y[:2] @ y[:2] - x[:2] @ x[:2], -2 * x[:2] @ y[:2]])
            if u @ u > 1e-5:
                f2 = u @ v / (u @ u)
                if (0.45 * K[0, 0]) ** 2 < f2 < (2.5 * K[0, 0]) ** 2:
                    candidates.append(np.sqrt(f2))
    if len(candidates) >= 3:
        f = np.median(candidates)
        if np.median(abs(np.asarray(candidates) - f)) < 0.12 * f:
            K[0, 0] = K[1, 1] = f


def refine(frames, init, coarse, land):
    """Refine 640 x 360 support tracks. All frame numbers are zero-based."""
    coarse = np.asarray(coarse, np.float32)
    if len(frames) < 2 or np.max(np.abs(coarse - coarse[0])) < 1:
        return coarse.copy()
    h, w = frames[0].shape[:2]
    f = 878 * w / 960
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    basis = np.linalg.inv(K) @ cv2.getPerspectiveTransform(unit, np.float32(init))
    ratio = np.linalg.norm(basis[:, 0]) / np.linalg.norm(basis[:, 1])
    patch = _bands(frames[0], np.asarray(init, float))[0]
    colors = np.median(patch[:, :, :6], (1, 2)), np.median(patch[:, :, -6:], (1, 2))
    interior = np.median(colors[1], axis=0)
    if abs(ratio - 297 / 210) < 0.14 and interior.mean() > 138 and np.ptp(interior) < 48:
        ratio = 297 / 210
    _lens(frames, coarse, colors, K, unit, ratio)
    plane = np.column_stack([(unit.astype(float) - 0.5) * [ratio, -1], np.zeros(4)])
    result = coarse.copy()
    previous = np.asarray(init, float)
    supported = np.zeros(len(coarse), bool)
    for i, frame in enumerate(frames):
        prior = previous + coarse[i] - coarse[max(0, i - 1)]
        lines = _lines(frame, prior, colors)
        if len(lines) < 2:
            q = prior * 0.85 + coarse[i] * 0.15
        else:
            try:
                q = _fit(prior, lines, plane, K)
            except (cv2.error, np.linalg.LinAlgError):
                q = prior
        if (
            not np.isfinite(q).all()
            or np.max(np.abs(q - prior)) > 17
            or not cv2.isContourConvex(np.float32(q))
        ):
            q = prior
        elif len(lines) >= 3 and q is not prior:
            supported[i] = True
        result[i] = previous = q
    if (
        supported.mean() < 0.5
        or not supported[max(0, land - 6) : land + 7].any()
        or np.max(np.abs(coarse - result)) > w * 0.2
    ):
        return coarse.copy()
    # Filter the fitted poses symmetrically, preserving the camera turn and
    # the timing of the grip. Reject a cut or a discontinuous reacquisition.
    smooth = cv2.GaussianBlur(result.reshape(-1, 8), (1, 0), 1.65).reshape(-1, 4, 2)
    if np.max(np.linalg.norm(np.diff(smooth, axis=0), axis=2)) > w * 0.05:
        return coarse.copy()
    return smooth

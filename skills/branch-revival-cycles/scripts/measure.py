"""Measure a supporting surface, the pinch and a second gesture on a small proxy."""

import cv2
import numpy as np
from gesture import contraction, refine_grip

W, H = 640, 360
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def project(M, p):
    return cv2.perspectiveTransform(np.float32(p).reshape(1, -1, 2), M)[0]


def spans(active, gap=4):
    ids = np.flatnonzero(active)
    return [
        (int(s[0]), int(s[-1]))
        for s in np.split(ids, np.flatnonzero(np.diff(ids) > gap) + 1)
        if len(s) >= 4
    ]


def fit_quad(edge, rough):
    # Regress the straight paper edges, keeping the corners out of the fit.
    points = edge[:, 0].astype("f")
    lines = []
    for a, b in zip(rough, np.roll(rough, -1, axis=0)):
        v = b - a
        t = (points - a) @ v / (v @ v)
        mid = points[(t > 0.095) & (t < 0.905)]
        dist = np.abs((mid - a) @ [v[1], -v[0]]) / np.linalg.norm(v)
        on = mid[dist < 9.0]
        if len(on) < 15:
            return rough
        dx, dy, x, y = cv2.fitLine(on, cv2.DIST_HUBER, 0, 0.02, 0.02).ravel()
        lines.append(np.array([-dy, dx, dy * x - dx * y]))
    a = np.cross(np.roll(lines, 1, axis=0), lines)
    if (np.abs(a[:, 2]) < 0.05).any():
        return rough
    q = a[:, :2] / a[:, 2:3]
    return q if np.max(np.abs(q - rough)) < 18.0 else rough


def find_paper(frame):
    f = cv2.GaussianBlur(frame, (5, 5), 1)
    v = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    sat = v[:, :, 1]
    lum = v[:, :, 2]
    masks = [
        (lum > l) & (sat < s)
        for l, s in [(140, 21), (135, 38), (170, 65), (196, 31), (205, 81), (113, 15)]
    ]
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    masks.append(cv2.Canny(gray, 20, 65) > 0)
    found = []
    kernel = np.ones((7, 7), np.uint8)
    for mask in masks:
        mask = cv2.morphologyEx(mask.astype("uint8") * 255, cv2.MORPH_CLOSE, kernel)
        edges, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for edge in edges:
            area = cv2.contourArea(edge)
            if not 0.11 * W * H < area < 0.82 * W * H:
                continue
            hull = cv2.convexHull(edge)
            coverage = area / max(1.0, cv2.contourArea(hull))
            if coverage < 0.865:
                continue
            for tol in (0.012, 0.023, 0.033, 0.048):
                p = cv2.approxPolyDP(hull, tol * cv2.arcLength(hull, True), True)
                if len(p) != 4:
                    continue
                a, b = np.split(p[:, 0][np.argsort(p[:, 0, 1])], 2)
                q = np.float32([*a[np.argsort(a[:, 0])], *b[np.argsort(-b[:, 0])]])
                if not cv2.isContourConvex(q):
                    continue
                if np.min(q[2:, 1]) - np.max(q[:2, 1]) < 55:
                    continue
                if np.min(q[:, 1]) < 2 or np.max(q[:, 1]) > H - 2:
                    continue
                if np.min(q[:, 0]) <= 2 or np.max(q[:, 0]) >= W - 3:
                    continue
                q = fit_quad(edge, q)
                ws = q[1, 0] - q[0, 0], q[2, 0] - q[3, 0]
                hs = q[3, 1] - q[0, 1], q[2, 1] - q[1, 1]
                aspect = sum(ws) / sum(hs)
                if not (
                    0.56 < aspect < 5.0
                    and 0.39 < ws[0] / ws[1] < 1.17
                    and 0.47 < hs[0] / hs[1] < 1.92
                ):
                    continue
                if min(ws) < W * 0.20 or min(hs) < H * 0.16:
                    continue
                score = (
                    coverage
                    + area / (W * H) * 0.5
                    - np.linalg.norm(q.mean(0) - [W * 0.5, H * 0.56]) / 750.0
                )
                found.append((score, q))
                break
    if not found:
        return None
    return max(found, key=lambda z: z[0])[1]


def skin_color(img):
    b, g, r = cv2.split(img)
    cr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    return ((cr >= 139) & (cv2.subtract(r, b) > 20) & (r > 47) & (cv2.subtract(r, g) > 11)).astype(
        "uint8"
    )


def warm_skin(frame, still):
    # A cast shadow darkens the support. It does not add the same red
    # chrominance as a fingertip. Use local changes, not brightness alone.
    c = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    c0 = cv2.cvtColor(still, cv2.COLOR_BGR2YCrCb)
    red = frame[:, :, 2]
    dy = cv2.subtract(c[:, :, 0], c0[:, :, 0], dtype=cv2.CV_16S)
    dc = cv2.subtract(c[:, :, 1], c0[:, :, 1], dtype=cv2.CV_16S)
    dr = cv2.subtract(red, still[:, :, 2], dtype=cv2.CV_16S)
    hue = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 0]
    core = ((hue < 11) | (hue > 170)) & (red > 58) & (c[:, :, 1] >= 135)
    fg = (
        (dr > 16)
        | (dc >= 5)
        | ((dc >= 2) & (hue < 9) & (dy > -16) & (dr > 4))
        | ((hue < 6) & (red > 90) & (dc > 0))
    ) & core
    fg |= (dr > 22) & (dy > 30) & (c[:, :, 1] > 138) & (hue < 20)
    return np.uint8(fg)


def moving_skin(f, still):
    r = f[:, :, 2]
    h = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 0]
    cr = cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    y0 = cv2.cvtColor(still, cv2.COLOR_BGR2YCrCb)
    skin = skin_color(f) > 0
    # seed only using high confidence reddish finger cores
    seed = (
        skin
        & ((h < 9) | (h > 170))
        & (cr > 148)
        & (r > 77)
        & (cv2.absdiff(f, still).max(axis=2) > 24)
    )
    seed &= (cv2.subtract(cr, y0[:, :, 1]) > 5) | (cv2.subtract(r, still[:, :, 2]) > 32)
    op = cv2.morphologyEx(seed.astype("uint8"), cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(op, 8)
    if n <= 1:
        return None
    idx = np.argmax(stats[1:, 4]) + 1
    if int(stats[idx, 4]) < 108:
        return None
    keep = np.uint8((stats[:, 4] > max(58, 0.06 * stats[idx, 4])))
    keep[0] = 0
    core = keep[labels]
    wide = cv2.dilate(core, np.ones((41, 41), "uint8"))
    skin &= (h < 16) | (h > 169)
    fg = wide & np.uint8(skin)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
    if n < 2:
        return None
    idx = np.argmax(stats[1:, 4]) + 1
    return labels == idx, bool(centroids[idx, 0] < W / 2), stats[idx, 4]


def measure_hand(frame, still, warm=False):
    # A skin-colour prior is combined with actual motion to ignore wood grain.
    skin = skin_color(frame)
    delta = np.max(cv2.absdiff(frame, still), axis=2)
    cr = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    fg = (
        warm_skin(frame, still)
        if warm
        else skin & np.uint8((delta > 22) | ((cr > 150) & (delta > 11)))
    )
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7) if warm else (5, 5), "uint8"))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
    if n < 2:
        return None
    idx = 1 + np.argmax(stats[1:, 4])
    x, y, w, h, area = stats[idx]
    if area < 380 or max(w, h) < 27 or w < 14 or h < 10:
        return None
    if x > W * 0.33 and x + w < W * 0.67 and y > H * 0.24 and y + h < H * 0.76:
        return None
    left = centroids[idx, 0] < W * 0.5
    return (labels == idx, left, int(area))


def pinch(mask):
    # Canonical view, fingers point right. Estimate the closing gap, not the wrist.
    ys, xs = np.where(mask)
    edge = int(np.percentile(xs, 99.9))
    pad = int(np.clip((edge - xs.min()) * 0.053, 6, 17))
    pts = []
    for inset in range(max(3, pad // 2), min(int(edge), pad * 3), 2):
        x = edge - inset
        line = mask[:, x]
        e = np.flatnonzero(np.diff(np.r_[0, line, 0]))
        pairs = e.reshape(-1, 2)
        pairs = pairs[pairs[:, 1] - pairs[:, 0] >= 4]
        if len(pairs) >= 2:
            a, b = pairs[-2:]
            if 1 < b[0] - a[1] < H * 0.33:
                pts.append((x, (a[1] + b[0]) / 2))
        if len(pts) == 3:
            break
    if pts:
        return [
            float(np.mean([p[0] for p in pts])) - pad * 0.38,
            float(np.median([p[1] for p in pts])),
        ]
    ys = ys[xs > edge - pad * 1.75]
    return [float(edge - pad), float((np.percentile(ys, 6) + np.percentile(ys, 94)) / 2)]


def features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lo = cv2.GaussianBlur(gray, (0, 0), 2.8)
    return cv2.addWeighted(gray, 2.1, lo, -1.1, 0)


def residual_flow(source, dest, points, guess, hand):
    # Initial flow comes from the last accepted pose. Reject tracks on the moving hand.
    args = {
        "winSize": (27, 27),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.025),
        "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
    }
    q, good, err = cv2.calcOpticalFlowPyrLK(source, dest, points, guess.copy(), **args)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(dest, source, q, points.copy(), **args)
    x, y = q.T.astype("i")
    take = (
        (good.flatten() > 0)
        & (ok.flatten() > 0)
        & (err.flatten() < 31)
        & (np.linalg.norm(back - points, axis=1) < 1.75)
        & (np.linalg.norm(q - guess, axis=1) < 34)
        & (x > 2)
        & (x < W - 3)
        & (y > 2)
        & (y < H - 3)
        & (hand[y.clip(0, H - 1), x.clip(0, W - 1)] == 0)
    )
    if take.sum() < 4:
        return None
    a, b = points[take], q[take]
    if np.ptp(a, axis=0).max() < 78:
        return None
    M, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.65)
    if M is None or mask.sum() < max(4, 0.36 * len(a)):
        return None
    return np.vstack([M, [0.0, 0.0, 1.0]])


def track_paper(frames, init):
    # Anchor static shots exactly. Determine any camera motion from real background pixels.
    static = np.repeat(init[None], len(frames), 0)
    still = frames[0]
    base = features(still)
    roi = np.zeros_like(base)
    cv2.fillConvexPoly(roi, np.int32(init), 255)
    roi = cv2.dilate(roi, np.ones((43, 43), "uint8"))
    points = cv2.goodFeaturesToTrack(base, 185, 0.00007, 9, mask=roi, blockSize=5)
    if points is None or len(points) < 5:
        if np.mean(cv2.absdiff(still, frames[-1])) > 18:
            raise ValueError(
                "平面纹理不够且背景变化大，无法可靠跟踪。请固定手机或换成带纹理的表面。"
            )
        return static, False, 0
    points = points.reshape(-1, 2)
    tests = [np.mean(cv2.absdiff(still, f)[roi > 0]) for f in frames[::8]]
    if np.percentile(tests, 50) < 3.0:
        return static, False, 1
    last = np.eye(3)
    out = [init]
    valid = 0
    prev = base
    for frame in frames[1:]:
        dest = features(frame)
        skin = skin_color(frame)
        if np.mean(skin) > 0.28:
            # Wood can share the hand's hue. Retain static texture as features.
            base_warp = cv2.warpPerspective(still, last, (W, H))
            skin &= np.uint8(np.max(cv2.absdiff(frame, base_warp), axis=2) > 42)
        skin = cv2.dilate(skin, np.ones((15, 15), "uint8"))
        move = residual_flow(base, dest, points, project(last, points), skin)
        if move is None:
            # During a large pan, continue on still-visible texture on the support.
            interest = cv2.warpPerspective(roi, last, (W, H))
            interest[skin > 0] = 0
            a = cv2.goodFeaturesToTrack(prev, 150, 0.00006, 9, mask=interest, blockSize=5)
            if a is not None and len(a) >= 5:
                a = a.reshape(-1, 2)
                change = residual_flow(prev, dest, a, a, skin)
                if change is not None:
                    move = change @ last
        if move is not None:
            scale = np.linalg.norm(move[:2, 0])
            shift = np.linalg.norm(project(move, init) - project(last, init), axis=1).max()
            if 0.72 < scale < 1.4 and shift < 26:
                last = move
                valid += 1
        out.append(project(last, init))
        prev = dest
    if np.percentile(np.linalg.norm(np.asarray(out) - init, axis=2).mean(1), 75) < 3.0:
        return static, False, valid
    if valid < len(frames) * 0.46:
        raise ValueError("镜头移动时跟踪丢失。请固定手机，保留一些可见纹理。")
    out = cv2.GaussianBlur(np.float32(out).reshape(-1, 8), (1, 0), 1.25)
    return out.reshape(-1, 4, 2), True, valid


def surface_info(frame, quad):
    region = np.zeros((H, W), "uint8")
    cv2.fillConvexPoly(region, np.int32(quad), 255)
    inner = cv2.erode(region, np.ones((15, 15), "uint8"))
    values = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[inner != 0]
    # Scale cancels in the norm ratio of the first two homography columns.
    M = cv2.getPerspectiveTransform(UNIT, quad)
    basis = np.linalg.inv([[878 / 1.5, 0, W / 2], [0, 878 / 1.5, H / 2], [0, 0, 1]]) @ M
    ratio = float(np.clip(np.linalg.norm(basis[:, 0]) / np.linalg.norm(basis[:, 1]), 0.54, 3.8))
    sat, lum = np.median(values[:, 1:], axis=0)
    if sat < 50 and lum > 138 and abs(ratio - 297 / 210) < 0.22:
        return "paper", 297 / 210
    return "book", ratio


def free_landing(t, right):
    # The hand moves inward and down, hesitates, then reverses or opens.
    u = (W - 1 - t[:, 0] if right else t[:, 0]) / W
    y = t[:, 1] / H
    speed = np.linalg.norm(np.gradient(t, axis=0), axis=1)
    s = y + 0.62 * u - 0.004 * np.minimum(speed, 18)
    lower = max(0.115, min(0.32, 0.72 * float(np.percentile(u, 93))))
    s[(u < lower) | (np.arange(len(s)) < 4)] = -5.0
    s[(u < 0.115) | (u > 0.805) | (y < 0.22) | (y > 0.935)] = -5.0
    if np.max(s) < 0:
        raise ValueError("落点靠近画外。请将捏住的手指伸到桌面中央附近，停一下再松开。")
    return s


def analyze(frames, side="auto", rest=False, surface="auto", elevation=42.0, span=None):
    if len(frames) < 226:
        raise ValueError("视频太短。请横屏连续拍约 10 秒，先留半秒空桌。")
    still = np.median(frames[:6], axis=0).astype("uint8")
    from calibrate import virtual_quad

    choices = (
        []
        if surface == "desk"
        else [q for f in [still, *frames[1:12:3]] if (q := find_paper(f)) is not None]
    )
    quad = np.median(choices, axis=0).astype("f") if len(choices) >= 2 else None
    mat_track = None
    if quad is None and surface == "auto":
        from mat_track import follow

        mat_track = follow(frames)
        if mat_track is not None:
            quad = mat_track[0]
    kind, aspect = surface_info(still, quad) if quad is not None else ("desk", 297 / 210)
    if mat_track is not None:
        # Robust physical aspect prior from several unobstructed poses.
        shape = [surface_info(frames[j], mat_track[j])[1] for j in range(0, len(frames), 18)]
        aspect = float(np.median(shape))
    sizes = []
    lr = []
    masks = []
    reaches = []
    grip = {}
    trigger = None
    pin = []
    pn2 = []
    warm = bool(np.mean(skin_color(still)[100:260, 140:500]) > 0.42)
    # Camera movement on a warm table can make the entire lower border look
    # like a hand. Switch to red fingertip seeds if the background is active.
    tone = skin_color(still) > 0
    busy = False
    if np.mean(tone) > 0.15 and not rest:
        change = np.median(
            [
                np.mean(np.max(cv2.absdiff(still, frames[i]), axis=2)[tone] > 22)
                for i in (11, 16, 63, 70, 77)
            ]
        )
        busy = bool(change > 0.18)
    for f in frames:
        found = (
            (moving_skin(f, still) if busy else measure_hand(f, still, warm)) if not rest else None
        )
        masks.append(found[0] if found else None)
        if not found:
            reaches.append(0)
            sizes.append(0)
            lr.append(False)
            pin.append([0, 0])
            pn2.append([0, 0])
            continue
        mask, left, area = found
        columns = np.nonzero(mask)[1]
        reaches.append(float(np.percentile(columns if left else W - 1 - columns, 99)))
        sizes.append(area)
        lr.append(left)
        pin.append(pinch(mask))
        pn2.append(pinch(mask[:, ::-1]))
    sizes = np.array(sizes)
    segments = [(a, b) for a, b in spans(sizes > 0, 6) if b - a >= 7 and b >= 13]
    if not rest and (not segments or segments[0][0] > 110):
        raise ValueError(
            "没有清楚看到第一下放枝动作。请从侧面捏着空气入画、轻触台面再松开。没有这一步时可以选静置开场。"
        )
    right = side == "right"
    if rest:
        first, last, land, near = 0, 0, 42, 84
        after = []
        trace = np.zeros((len(frames), 2), "f")
        closest = 96
    else:
        first, last = segments[0]
        if side == "auto":
            right = not bool(np.mean(lr[first : min(first + 18, last + 1)]) > 0.5)
        trace = np.array(pn2 if right else pin)
        valid = np.flatnonzero(sizes > 0)
        trace = np.column_stack(
            [np.interp(np.arange(len(frames)), valid, p) for p in trace[valid].T]
        )
        trace = cv2.GaussianBlur(trace.astype("f"), (1, 0), 1.12)
        if right:
            trace[:, 0] = W - 1 - trace[:, 0]
        last = min(first + 62, last, 124)
        if last - first < 7:
            raise ValueError("手进入得太快，请让捏起与落下动作连贯，放下时稍停一下。")
        # A release occurs at the bottom of the wrist arc while the pinch is over the sheet.
        t = trace[first : last + 1]
        score = free_landing(t, right)
        if quad is not None:
            qp = project(cv2.getPerspectiveTransform(quad, UNIT), t)
            u = 1 - qp[:, 0] if right else qp[:, 0]
            qs = qp[:, 1] - 0.80 * np.maximum(0, 0.24 - u) - 0.55 * np.maximum(0, u - 0.47)
            qs[(u < 0.04) | (u > 0.79) | (qp[:, 1] > 1.09) | (qp[:, 1] < 0.13)] = -5
            # A book off to one side should not hijack a gesture elsewhere.
            if qs.max() >= 0.13 and qs[np.argmax(score)] > -0.4:
                score = qs
            else:
                quad = None
        land = first + int(np.argmax(score))
        # Prefer the first moment of contact, even if the pinch lingers.
        plateau = np.flatnonzero(score >= score.max() - 0.022)
        if len(plateau) > 1:
            land = first + int(np.rint(np.mean(plateau[:8])))
        first, land, grip = refine_grip(frames, still, masks, trace, first, last, land, right)
        if land - first < 3:
            raise ValueError("请先留半秒空桌，手从画外捏着空气进入。")
        # A hand can relax and reopen without completely leaving the frame.
        # Find the first clear expansion after a local post-release minimum.
        after = [
            (a, b)
            for a, b in segments[1:]
            if land + 9 < a < len(frames) - 55
            and np.max(sizes[a : b + 1]) >= max(700, 0.16 * sizes[land])
        ]
        stop = min(land + 80, segments[0][1])
        if stop > land + 24:
            smooth = np.convolve(sizes, np.ones(5) / 5, mode="same")
            trough, peak = land + 12, None
            for i in range(land + 12, stop):
                if smooth[i] < smooth[trough]:
                    trough = i
                if i - trough >= 5 and smooth[i] > 1.34 * max(2200, smooth[trough]):
                    peak = trough + int(np.argmax(smooth[trough : min(i + 18, stop)]))
                    break
            if peak is not None:
                after.insert(0, (trough, min(peak + 14, stop)))
                segments = [(first, trough - 1), (trough, segments[0][1]), *segments[1:]]
        near = after[0][0] if after else min(land + 42, len(frames) - 75)
        closest = near + 12
        if after:
            h1 = min(after[0][1], near + 40)
            closest = max(near + 5, near + int(np.argmax(sizes[near : h1 + 1])))
            trigger = contraction(near, after[0][1], reaches, sizes)
    point = np.float32([W * (0.66 if right else 0.34), H * 0.64]) if rest else trace[land]
    if quad is not None:
        if mat_track is not None:
            quads = mat_track
            moving = bool(np.percentile(np.linalg.norm(quads - quads[0], axis=2), 80) > 2)
            count = len(frames)
        else:
            quads, moving, count = track_paper(frames, quad)
        if moving and mat_track is None:
            from surface_flow import refine

            quads = refine(frames, quad, quads, land)
        if rest:
            point = project(
                cv2.getPerspectiveTransform(UNIT, quads[land]), [[0.65 if right else 0.35, 0.72]]
            )[0]
        pos = project(cv2.getPerspectiveTransform(quads[land], UNIT), [point])[0]
        if right:
            pos[0] = 1 - pos[0]
        if pos[0] > 0.66 or pos[0] < 0.025 or pos[1] < 0.19 or pos[1] > 1.07:
            quad = None
    if quad is None:
        kind, aspect = "desk", 297 / 210
        at = virtual_quad(point, right, span, 90.0 - elevation)
        area = np.float32([[80, 70], [560, 70], [610, 340], [30, 340]])
        tracked, moving, count = track_paper(frames, area)
        quads = np.array(
            [project(cv2.getPerspectiveTransform(tracked[land], p), at) for p in tracked]
        )
        quad = quads[0]
        pos = project(cv2.getPerspectiveTransform(at, UNIT), [point])[0]
        if right:
            pos[0] = 1 - pos[0]
    return {
        "surface": kind,
        "warm": warm,
        "busy": busy,
        "aspect": aspect,
        "first": first,
        "land": land,
        "release": last,
        "near": near,
        "closest": closest,
        "right": right,
        "rest": rest,
        "segments": segments,
        "gesture": bool(after),
        "trigger": trigger,
        "grip": grip,
        "quad": quad,
        "quads": quads,
        "moving": moving,
        "anchors": count,
        "trace": trace,
        "pos": pos,
        "point": point,
        "still": still,
    }

"""Opening, pinch and second gesture measurements in 640 x 360 proxy coordinates."""

import cv2
import numpy as np
from scipy.ndimage import median_filter


def opening_offset(frames, length):
    """Skip a separate false start only when a full, clean entrance is available."""
    from measure import measure_hand, moving_skin, spans

    spare = len(frames) - length
    if spare <= 0:
        return 0
    probe = frames[: min(len(frames), spare + 54)]
    still = np.median(probe[:6], axis=0).astype("uint8")

    def runs_for(detector):
        active = []
        for frame in probe:
            found = detector(frame, still)
            active.append(found is not None and found[2] > 440)
        return spans(active, gap=2)

    runs = runs_for(moving_skin)
    # Video range and matrix conversion can shift all red seeds outside
    # the narrow hue band. Only fall back if no sustained reach survived.
    if not any(b - a >= 8 for a, b in runs):
        runs = runs_for(lambda frame, plate: measure_hand(frame, plate, warm=True))
    for j, (a, b) in enumerate(runs):
        if b - a < 8:
            continue
        # A real placement lasts longer than a hand passing through one edge.
        # Leave the actual lead-in intact on a normal, single-entrance take.
        if j == 0:
            return 0
        end = runs[j - 1][1]
        if a - end < 5 or end + 1 > spare:
            return 0
        return min(spare, max(end + 1, a - 6))
    return 0


def contraction(near, leave, reach, areas):
    """Measure curl or withdrawal AFTER maximum reach, independent of the cut."""
    stop = min(leave, len(reach) - 1)
    values = np.asarray(reach[near : stop + 1], float)
    sizes = np.asarray(areas[near : stop + 1], float)
    ok = np.flatnonzero((sizes > 0) & (values > 0))
    if len(ok) < 5:
        return stop
    x = np.arange(len(values))
    reach = median_filter(np.interp(x, ok, values[ok]), 3, mode="nearest")
    size = median_filter(np.interp(x, ok, sizes[ok]), 3, mode="nearest")
    peak = int(np.argmax(reach))
    peak_area = max(1, size[max(0, peak - 3) : peak + 4].max())
    # A passing wrist can make a larger silhouette than an outstretched hand.
    # Require some closing travel as well as a decrease in silhouette area.
    retreat = (reach[peak] - reach) / max(1, reach[peak])
    closing = (retreat >= 0.28) | ((retreat >= 0.16) & (size <= peak_area * 0.60))
    for i in range(peak + 3, len(values) - 1):
        if closing[i] and closing[i + 1]:
            return near + i + 1
    return stop


def pad_pair(frame, still, mask, right):
    """Find two opposed pads and the contour of the near thumb. Never infer a
    gap from just one silhouette touching the top of the image."""
    if right:
        frame, still, mask = frame[:, ::-1], still[:, ::-1], mask[:, ::-1]
    b, g, r = cv2.split(frame.astype("f"))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cr = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype("f")
    cr0 = cv2.cvtColor(still, cv2.COLOR_BGR2YCrCb)[:, :, 1].astype("f")
    skin = (
        (r - g > 17)
        & (r - b > 24)
        & (r > 62)
        & (cr > 141)
        & ((cr - cr0 > 5) | (r - still[:, :, 2] > 29))
        & ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 170))
    )
    skin = cv2.morphologyEx(skin.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    # At a side entrance the two fingertips can be disconnected until the
    # palm clears the edge. Keep enough room for both sides of the pinch.
    border = np.any(mask[:, :3])
    diameter = 59 if border and mask.sum() < 2500 else 37
    skin *= cv2.dilate(mask.astype("uint8"), np.ones((diameter, diameter), "uint8"))
    xs = np.nonzero(skin)[1]
    if len(xs) < 200:
        return None
    edge = int(np.percentile(xs, 99.8))
    size = np.clip(np.sqrt(len(xs)) * 0.18, 9, 22)
    samples = []
    for x in range(max(0, edge - round(2.3 * size)), edge - 3):
        line = skin[:, x].astype(int)
        pairs = np.flatnonzero(np.diff(np.r_[0, line, 0])).reshape(-1, 2)
        pairs = pairs[pairs[:, 1] - pairs[:, 0] >= 7]
        if len(pairs) < 2:
            continue
        (a, b), (c, d) = pairs[-2:]
        if 1 <= c - b <= min(36, (b - a + d - c) * 0.66) and d - c >= 10:
            samples.append([x, b, c, d])
    if len(samples) < 4:
        return None
    points = np.asarray(samples, float)
    centers = points[:, 1:3].mean(axis=1)
    points = points[np.abs(centers - np.median(centers)) < max(5, size * 0.58)]
    if len(points) < 4:
        return None
    # Estimate the pad edge near the grip rather than averaging the entire hand.
    x = np.clip(edge - 1.16 * size, points[0, 0], points[-1, 0])
    close = points[np.argsort(np.abs(points[:, 0] - x))[:7]]
    top, bottom, base = np.median(close[:, 1:], axis=0)
    y = (top + bottom) * 0.5
    if min(y, frame.shape[0] - y) < 3:
        return None
    span = np.clip(base - bottom, 10, 48)
    # A gentle curve extrapolates only the short occluded section of the thumb.
    u = np.linspace(-1.8, 1.0, 8)
    xp = x + span * u
    v = np.interp(xp, points[:, 0], points[:, 2])
    v += np.maximum(0, xp - points[-1, 0]) * 0.65
    v = np.clip(v, bottom - span * 0.45, bottom + span * 0.85)
    if right:
        xp, x = frame.shape[1] - 1 - xp, frame.shape[1] - 1 - x
    return [float(x), float(y)], dict(
        x=float(x),
        y=float(y),
        half_gap=float((bottom - top) * 0.5),
        reach=float(edge),
        span=float(span),
        edge=sorted(np.column_stack([xp, v]).tolist()),
    )


def refine_grip(frames, still, masks, trace, first, last, land, right):
    """Keep original timing (including repeated frames), ignoring failed contour fits."""
    candidates = {}
    for i in range(first, min(last, land + 4) + 1):
        if masks[i] is None:
            continue
        pair = pad_pair(frames[i], still, masks[i], right)
        if pair is None:
            continue
        xy, profile = pair
        if np.linalg.norm(np.array(xy) - trace[i]) < 72:
            candidates[i] = profile
    # A single ring or crease is too fragile to move the entire branch.
    good = {i: p for i, p in candidates.items() if any(i + j in candidates for j in (-2, -1, 1, 2))}
    if not good or min(good) >= land - 2 or len(good) < 0.42 * (land - first):
        return first, land, {}
    start = min(good)
    if start - first > max(4, (land - first) // 3):
        start = first
    # Touchdown is the onset of the low point, not the middle of a pause.
    around = [i for i in good if abs(i - land) <= 3]
    if around:
        bottom = max(good[i]["y"] for i in around)
        land = min(i for i in around if good[i]["y"] >= bottom - 1.6)
    for i, p in good.items():
        trace[i] = [p["x"], p["y"]]
    for a, b in zip(list(good), list(good)[1:]):
        if 1 < b - a <= 3:
            for j in range(a + 1, b):
                trace[j] = trace[a] + (trace[b] - trace[a]) * (j - a) / (b - a)
    return start, land, {str(i): p for i, p in good.items() if i <= land + 2}

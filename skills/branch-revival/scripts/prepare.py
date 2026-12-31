"""Calibrate a desk shot and animate the camera and branch at 30 fps."""

import argparse, json, subprocess as sp
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator

N = 283
A4 = np.array(
    [[-1.485, 1.05, 0], [1.485, 1.05, 0], [1.485, -1.05, 0], [-1.485, -1.05, 0]], np.float64
)
# A geometric construction plane for the mesh, independent of new footage.
CARD = np.array(
    [[190.04058, 154.7408], [750.59345, 128.64634], [931.63874, 398.41512], [36.09591, 441.73113]],
    dtype=np.float64,
)


def K(f):
    return np.array([[f, 0, 480], [0, f, 270], [0, 0, 1]], np.float64)


def solve(quad, f, plane=A4):
    a = np.array(quad, np.float64).reshape(4, 2)
    if (
        not cv2.isContourConvex(a.astype("f"))
        or cv2.contourArea(a.astype("f"), oriented=True) < 8000
    ):
        raise ValueError(
            "The paper must run clockwise from the far left and be large enough to measure"
        )
    flag, rv, tr = cv2.solvePnP(plane, a, K(f), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not flag:
        raise RuntimeError("Bad plane pose")
    r = cv2.Rodrigues(rv)[0]
    p = -r.T @ tr[:, 0]
    if p[2] <= 0:
        raise ValueError("Camera is below the desk. Check corner order.")
    residual = np.linalg.norm(
        cv2.projectPoints(plane, rv, tr, K(f), None)[0].reshape(4, 2) - a, axis=1
    )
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


def integer(v, field):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{field} must be an integer frame")
    return v


def observations(entries, shape):
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Supply at least one measured frame")
    for k, v in entries.items():
        if (
            not isinstance(k, str)
            or not k.isascii()
            or not k.isdigit()
            or not 0 <= int(k) < N
            or str(int(k)) != k
        ):
            raise ValueError("Frame keys must be unpadded strings from 0 to 282")
        points = np.asarray(v)
        if points.shape != shape or points.dtype.kind not in "uif" or not np.isfinite(points).all():
            raise ValueError(f"Frame {k} needs finite coordinates of shape {shape}")


def motion(cfg):
    # Time-warp the plant and the optics, never resample the user's gesture.
    b = cfg.get("beats", {})
    names = ("land", "near", "peek", "far", "settle")
    if set(b) - set(names):
        raise ValueError("Unknown beat. Choose land, near, peek, far or settle")
    default = [42, 84, 121, 175, 247]
    keys = [integer(b.get(n, v), n) for n, v in zip(names, default)]
    start = integer(cfg.get("entry", 15), "entry")
    if cfg.get("placed", False):
        start = 0
    if not isinstance(cfg.get("placed", False), bool):
        raise ValueError("placed must be true or false")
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
    sizes = np.asarray([cfg.get("width_mm", 297), cfg.get("depth_mm", 210)], dtype=float)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Support dimensions must be positive in millimetres")
    plane = A4 * np.array([sizes[0] / 297, sizes[1] / 210, 1.0])
    paper = cfg["paper"]
    if not isinstance(paper, dict) or not paper:
        raise ValueError("A paper track is required")
    cal = solve(CARD, 878)
    base = cal[:2]
    pivot = floor(base, [375, 335], 0.048, 878)
    tip = floor(base, [774, 260], 0.0075, 878)
    observations(paper, (4, 2))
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
    if placed and keys:
        raise ValueError("Use contact without pinch when placed=true")
    if not placed:
        observations(keys, (4,))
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
    observations({"0": xy, "1": xy2}, (2,))
    scale = 1.0
    for i in range(5):
        fulcrum = floor(cam, xy, pivot[2] * scale, f)
        far = floor(cam, xy2, tip[2] * scale, f)
        d = (far - fulcrum)[:2]
        axis = (tip - pivot)[:2]
        scale = np.linalg.norm(d) / np.linalg.norm(axis)
        yaw = np.arctan2(d[1], d[0]) - np.arctan2(axis[1], axis[0])
    if not 0.25 < scale < 2.6:
        raise ValueError(
            "Branch size is implausible. Confirm the contact, tip and paper positions."
        )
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


def prep(src, d, start):
    streams = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                str(src),
            ]
        )
    )["streams"]
    if not streams:
        raise ValueError("No video stream in the supplied file")
    info = streams[0]
    w, h = info["width"], info["height"]
    rotation = next(
        (float(x["rotation"]) for x in info.get("side_data_list", []) if "rotation" in x),
        float(info.get("tags", {}).get("rotate", 0)),
    )
    if round(rotation / 90) % 2:
        w, h = h, w
    if info.get("duration") not in (None, "N/A") and float(info["duration"]) - start < (N - 1) / 30:
        raise ValueError("Clip too short at this start time. Need 283 frames at 30 fps.")
    if abs(w / h - 16 / 9) > 0.022:
        raise ValueError(
            "Select a 16:9 landscape crop first. Keep the hand and both endpoints in frame."
        )
    if start < 0:
        raise ValueError("negative start")
    raw = d / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if any(raw.glob("*.png")):
        raise FileExistsError(
            "Pick a fresh work folder so frames from different plates cannot be mixed"
        )
    vf = "fps=30,"
    if info.get("color_transfer") in ("arib-std-b67", "smpte2084"):
        vf += "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=limited,format=yuv444p10le,"
    vf += "scale=3840:2160:flags=lanczos:in_color_matrix=bt709,format=rgb24"
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-ss",
            str(start),
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            vf,
            "-frames:v",
            str(N),
            "-compression_level",
            "2",
            "-start_number",
            "0",
            str(raw / "%03d.png"),
        ],
        check=True,
    )
    if not all((raw / ("%03d.png" % j)).is_file() for j in range(N)):
        raise ValueError("This preset needs 283 consecutive frames at 30 fps")
    print("source", w, h, info.get("color_transfer"), "frames", N)
    return dict(
        display_width=w,
        display_height=h,
        transfer=info.get("color_transfer", "unspecified"),
        frame_rate=info.get("avg_frame_rate", "unknown"),
        rotation=rotation,
    )


def guide(work, d):
    # Lightweight registration images. The dots show constraint positions, never the final effect.
    def pair(a):
        return np.array(a[:3]), np.array(a[3:]).reshape(3, 3)

    base = pair(d["base"])
    p = floor(base, [375, 335], 0.048, 878) * d["scale"]
    v = floor(base, [774, 260], 0.0075, 878) * d["scale"]
    pivot = d["land"]
    entry = d["show_frame"]
    ids = sorted(
        set(
            [
                0,
                pivot,
                N - 1,
                *range(entry, pivot, 4),
                *range(pivot + 1, N, 12),
                *[
                    int(np.argmin(np.abs(np.array(d["motion"]) - t)))
                    for t in (55, 84, 94, 113, 121, 175, 202, 247)
                ],
            ]
        )
    )
    out = work / "guide"
    out.mkdir(exist_ok=True)
    for f in ids:
        src = work / "raw" / ("%03d.png" % f)
        if not src.is_file():
            raise FileNotFoundError("Extract the plate before generating the guide")
        a = cv2.resize(
            cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_REDUCED_COLOR_2),
            (960, 540),
            interpolation=cv2.INTER_AREA,
        )
        support = np.rint(d["support"][f]).astype("i")
        cv2.polylines(a, [support], True, (43, 193, 104), 1, cv2.LINE_AA)
        for j, xy in enumerate(support):
            cv2.circle(a, xy, 5, (44, 42, 26), 2, cv2.LINE_AA)
            cv2.putText(
                a,
                chr(65 + j),
                xy + [9, -8],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (60, 75, 52),
                2,
                cv2.LINE_AA,
            )
        if f >= entry:
            o, r = pair(d["twig"][f])
            c = pair(d["camera"][f])
            pt, tip = [np.rint(project(c, o + r @ u, d["f"])).astype("i") for u in (p, v)]
            cv2.line(a, pt, tip, (151, 51, 64), 1, cv2.LINE_AA)
            cv2.circle(a, pt, 8, (32, 110, 235), 2, cv2.LINE_AA)
            cv2.drawMarker(a, tip, (173, 76, 41), cv2.MARKER_CROSS, 15, 2)
        cv2.rectangle(a, (0, 0), (239, 36), (17, 38, 31), -1)
        cv2.putText(
            a,
            "shot %03d   plant %05.1f" % (f, d["motion"][f]),
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (242, 252, 243),
            1,
            cv2.LINE_AA,
        )
        cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(out / ("%03d.jpg" % f))
    dump(out / "index.json", {"current": [f"{f:03d}.jpg" for f in ids]})
    print("registration guide", out, len(ids))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--video", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--marks", type=Path)
    p.add_argument(
        "--guide", action="store_true", help="Draw the camera plane and pinch axis on real frames"
    )
    p.add_argument(
        "--test-stage",
        action="store_true",
        help="Construct a generic geometric workbench, without video or tracking",
    )
    a = p.parse_args()
    d = a.work.resolve()
    if a.guide and not a.marks:
        p.error("Use --marks for the guide")
    if not (a.video or a.marks or a.test_stage):
        p.error("Pass --video, --marks or --test-stage")
    if a.test_stage and (a.marks or a.video):
        p.error("Use the geometric test in a separate folder")
    d.mkdir(parents=True, exist_ok=True)
    if a.video:
        prep(a.video, d, a.start)
    if a.test_stage or a.marks:
        if a.test_stage and (d / "capture.json").exists():
            raise FileExistsError(d / "capture.json")
        cfg = (
            dict(placed=True, paper={"42": CARD.tolist()}, contact=[375, 335], tip=[774, 260])
            if a.test_stage
            else json.loads(a.marks.read_text(encoding="utf-8-sig"))
        )
        q = trajectory(cfg)
        dump(d / "capture.json", q)
        print(d / "capture.json")
        if a.guide:
            guide(d, q)


if __name__ == "__main__":
    main()

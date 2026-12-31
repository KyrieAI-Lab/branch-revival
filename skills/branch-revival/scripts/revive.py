"""Local operator for branch-revival. No network, account or GUI access."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
N = 283
FPS = 30
FORBIDDEN = {
    "raw",
    "mask",
    "boards",
    "guide",
    "edit",
    "results",
    "check",
    "motioncheck",
    "save",
    "scripts",
    "agents",
    "references",
    "history",
    "con",
    "prn",
    "aux",
    "nul",
    *(f"{prefix}{n}" for prefix in ("com", "lpt") for n in range(1, 10)),
}
DEFAULT_PASS = "take01"
PROFILE = {"hd": (48, 50), "uhd": (256, 100)}


def filehash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def try_blender(path=None):
    value = path or os.environ.get("BLENDER") or "blender"
    found = shutil.which(str(value))
    if found:
        return str(Path(found).resolve())
    if Path(value).expanduser().is_file():
        return str(Path(value).expanduser().resolve())
    return None


def check_tools(args):
    missing = []
    for pkg in ["numpy", "scipy", "cv2"]:
        ok = importlib.util.find_spec(pkg) is not None
        print(pkg, "OK" if ok else "MISSING")
        if not ok:
            missing.append(pkg)
    for name in ("ffmpeg", "ffprobe"):
        cmd = shutil.which(name)
        if not cmd:
            missing.append(name)
            continue
        print(sp.check_output([cmd, "-version"]).decode(errors="replace").splitlines()[0])
    if shutil.which("ffmpeg"):
        filters = sp.check_output(["ffmpeg", "-hide_banner", "-filters"], stderr=sp.STDOUT)
        enc = sp.check_output(["ffmpeg", "-hide_banner", "-encoders"], stderr=sp.STDOUT)
        print("HDR zscale + tonemap:", all(key in filters for key in (b" zscale ", b" tonemap ")))
        if not all(key in enc for key in (b" libx264 ", b" png ")):
            missing.append("FFmpeg with libx264 and PNG")
    if "cv2" not in missing and "numpy" not in missing:
        import cv2
        import numpy as np
        import tempfile

        # OpenCV's EXR codec may use narrow paths on Windows. Use a relative
        # filename in a private, temporary working directory for this probe.
        with tempfile.TemporaryDirectory() as probe:
            prior = Path.cwd()
            try:
                os.chdir(probe)
                ok = cv2.imwrite("probe.exr", np.zeros((4, 4, 4), np.float32))
                a = cv2.imread("probe.exr", -1) if ok else None
                if a is None or a.shape != (4, 4, 4):
                    missing.append("OpenEXR")
            except cv2.error:
                missing.append("OpenEXR support in OpenCV")
            finally:
                os.chdir(prior)
    exe = try_blender(args.blender)
    if exe:
        version = sp.check_output([exe, "--version"]).decode(errors="replace").splitlines()[0]
        print(version, exe)
        if not re.search(r"\bBlender 4\.5\.", version):
            print(
                "For rendering use Blender 4.5 LTS. Other versions can only be used to test geometry."
            )
    else:
        print(
            "Blender not found. Set BLENDER or specify the executable with --blender."
        )
    if missing:
        raise RuntimeError("Missing: " + ", ".join(missing))
    print(
        "Preparation and compositing tools are ready. Verify Cycles with a proof frame."
    )


def workspace(value):
    d = Path(value).expanduser().resolve()
    if d.is_relative_to(HERE.parent) or HERE.parent.is_relative_to(d):
        raise ValueError("Use an external work directory, outside the installed skill.")
    return d


def img(work, i):
    import cv2
    import numpy as np

    p = work / "raw" / f"{i:03d}.png"
    frame = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if frame is None:
        raise ValueError(f"Unreadable frame {i}")
    return cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)


def store_image(path, v):
    import cv2

    path.parent.mkdir(exist_ok=True, parents=True)
    ok, data = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    data.tofile(str(path))


def overview(work, ids=None):
    import cv2
    import numpy as np

    if ids is None:
        ids = sorted(
            set(
                [
                    0,
                    9,
                    15,
                    20,
                    25,
                    30,
                    35,
                    40,
                    45,
                    50,
                    55,
                    65,
                    75,
                    85,
                    95,
                    105,
                    115,
                    125,
                    140,
                    165,
                    190,
                    210,
                    230,
                    255,
                    282,
                ]
            )
        )
    imgs = []
    for n in ids:
        a = cv2.resize(img(work, n), (384, 216), interpolation=cv2.INTER_AREA)
        tile = np.empty((245, 384, 3), np.uint8)
        tile[:216] = a
        tile[216:] = (25, 43, 34)
        cv2.putText(
            tile,
            f"{n:03d}    {n / FPS:.2f} s",
            (10, 237),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (233, 247, 219),
            1,
            cv2.LINE_AA,
        )
        imgs.append(tile)
    while len(imgs) % 5:
        imgs.append(np.zeros_like(imgs[0]))
    sheet = np.vstack([np.hstack(imgs[k : k + 5]) for k in range(0, len(imgs), 5)])
    dst = work / "boards" / "overview.jpg"
    store_image(dst, sheet)
    print("Inspect motion and choose the actual frame numbers:", dst)


def parse_ids(values):
    ids = []
    for token in values:
        if not re.fullmatch(r"\d{1,3}(?:-\d{1,3}(?:-\d{1,3})?)?", token):
            raise ValueError("Use frame numbers or inclusive first-last[-stride] ranges")
        seq = list(map(int, token.split("-")))
        a = seq[0]
        b = seq[1] if len(seq) > 1 else a
        step = seq[2] if len(seq) > 2 else 1
        if not (0 <= a <= b < N and step > 0):
            raise ValueError(f"Invalid frame interval: {token}")
        ids.extend(range(a, b + 1, step))
    return sorted(set(ids))


def frames(work, tokens):
    import cv2

    ids = parse_ids(tokens)
    for n in ids:
        im = img(work, n)
        # Keep an unobstructed frame and a same-size grid. Coordinates match the solve directly.
        store_image(work / "boards" / f"{n:03d}.jpg", im)
        grid = im.copy()
        for x in range(0, 960, 50):
            cv2.line(grid, (x, 0), (x, 539), (30, 112, 59), 1)
        for y in range(0, 540, 50):
            cv2.line(grid, (0, y), (959, y), (30, 112, 59), 1)
        grid = cv2.addWeighted(im, 0.69, grid, 0.31, 0)
        for x in range(100, 960, 100):
            for y in (18, 534):
                cv2.putText(
                    grid,
                    str(x),
                    (x + 2, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (36, 63, 22),
                    1,
                    cv2.LINE_AA,
                )
        for y in range(50, 540, 50):
            for x in (2, 920):
                cv2.putText(
                    grid,
                    str(y),
                    (x, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (36, 63, 22),
                    1,
                    cv2.LINE_AA,
                )
        store_image(work / "boards" / f"{n:03d}-grid.jpg", grid)
    print("960x540 measurement views:", len(ids), work / "boards")


def inspect(work, args):
    from prepare import prep, dump

    if args.video:
        video = Path(args.video).expanduser().resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        if (work / "capture.json").exists() or (work / "shot.json").exists():
            raise ValueError(
                "For an existing shot, omit --video to rebuild only the overview. Start a new directory to change footage."
            )
        if not math.isfinite(args.start) or args.start < 0:
            raise ValueError("Bad clip start")
        work.mkdir(exist_ok=True, parents=True)
        info = prep(video, work, args.start)
        dump(
            work / "shot.json",
            {
                "sha256": filehash(video),
                "start": args.start,
                "source": info,
                "frames": N,
                "fps": FPS,
            },
        )
    else:
        for i in range(N):
            if not (work / "raw" / f"{i:03d}.png").is_file():
                raise ValueError(
                    "No complete plate. Use inspect WORK --video PATH with a new work directory."
                )
    overview(work)
    print(
        "The agent should inspect the shot, measure it with frames and create marks.json. Never request coordinates from the camera owner."
    )


def registration(work, args):
    from prepare import trajectory, guide, dump

    cfgpath = (args.marks or work / "marks.json").resolve()
    if cfgpath == (work / "capture.json").resolve():
        raise ValueError("Do not use the generated camera track as input marks")
    cfg = json.loads(cfgpath.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("Expected a JSON object containing observations")
    if args.refine:
        from track import follow

        if len(cfg.get("paper", {})) < 2:
            raise ValueError("A locked shot needs only register without --refine")
        cfg = follow(work, cfg)
        revised = work / "refined.json"
        if revised.resolve() == cfgpath:
            raise ValueError("Pass original marks to --refine")
        dump(revised, cfg)
    solution = trajectory(cfg)
    if solution["residual"] > 6:
        print(
            "REVIEW reprojection residual above 6 pixels. Inspect support corners and focal length before rendering."
        )
    dest = work / "capture.json"
    if dest.exists():
        old = filehash(dest)
        backup = work / "history" / (old + ".json")
        if not backup.exists():
            backup.parent.mkdir(exist_ok=True)
            shutil.copyfile(dest, backup)
    guide(work, solution)
    dump(dest, solution)
    print("Use the guide to verify paper registration and contact.", dest)
    print("Scene and calibration:", HERE / "tree.py", dest)


def frame_groups(sol, stage):
    """Map example animation landmarks to the measured camera timeline."""
    start = int(sol["show_frame"])
    samples = sol["motion"]
    if (
        len(samples) != N
        or not (0 <= start < int(sol["land"]) < N)
        or any(not math.isfinite(v) for v in samples)
        or any(a >= b for a, b in zip(samples, samples[1:]))
    ):
        raise ValueError("Bad measured timeline")

    def when(t):
        return min(range(start, N), key=lambda i: abs(samples[i] - t))

    if stage == "render":
        return list(range(start, N)), list(range(N))
    key = sorted({when(t) for t in (42, 94, 121, 175, 247)})
    if stage == "proof":
        return key, key
    if stage == "preview":
        lo = max(start, when(84) - 6)
        hi = min(N - 1, when(121) + 8)
        span = list(range(lo, hi + 1))
        return sorted(set(span + key)), span
    raise ValueError(stage)


def intervals(seq):
    groups = []
    for x in seq:
        if groups and x == groups[-1][1] + 1:
            groups[-1][1] = x
        else:
            groups.append([x, x])
    return [str(a) if a == b else f"{a}-{b}" for a, b in groups]


def safe_pass(name):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", name) or name.lower() in FORBIDDEN:
        raise ValueError(
            "Use a simple pass name such as take01. Keep inputs and render folders separate."
        )
    return name


def read_plan(work):
    path = work / "capture.json"
    if not path.is_file():
        raise ValueError("Register the actual video before rendering.")
    sig = hashlib.sha256(path.read_bytes() + (HERE / "tree.py").read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding="utf8")), sig


def verify(work, folder, frames, profile):
    sol, sig = read_plan(work)
    samples, pct = PROFILE[profile]
    done = []
    remaining = []
    seconds = []
    for n in frames:
        q = work / folder / f"{n:03d}.json"
        if not q.is_file():
            remaining.append(n)
            continue
        m = json.loads(q.read_text(encoding="utf8"))
        if (m.get("frame"), m.get("signature"), m.get("samples"), m.get("pct")) != (
            n,
            sig,
            samples,
            pct,
        ):
            raise ValueError(
                f"Pass {n} has a different setup. Use a new --passes value or restore the matching calibration and tree.py."
            )
        intact = True
        for ext, key in [(".exr", "nbytes"), (".paper.exr", "paper_bytes")]:
            p = q.with_suffix(ext)
            if not p.exists() or p.stat().st_size != m[key]:
                intact = False
                break
            with p.open("rb") as f:
                if f.read(4) != b"v/1\x01":
                    raise ValueError(
                        f"Invalid EXR header on {p}. Re-transfer or render in a fresh pass."
                    )
        if not intact:
            remaining.append(n)
            continue
        done.append(n)
        seconds.append(float(m.get("seconds", 0)))
    return done, remaining, seconds


def display_status(work, folder, profile):
    sol, _ = read_plan(work)
    full, _ = frame_groups(sol, "render")
    done, todo, seconds = verify(work, folder, full, profile)
    print(
        "Verified Cycles frames",
        len(done),
        "/",
        len(full),
        "; real plate before entry:",
        sol["show_frame"],
    )
    print("First continuous span including the pre-roll:", todo[0] if todo else N, "frames")
    print("Remaining:", " ".join(intervals(todo)) or "none")
    if seconds:
        print("Accumulated Cycles seconds:", round(sum(seconds), 1))
        if todo and len(seconds) >= 3 and min(seconds) > 0:
            minutes = sum(seconds) / len(seconds) * len(todo) / 60
            print(
                "Remaining render minutes at the observed mean:",
                round(minutes, 1),
                "(one device, current workload only, excludes transfers and compositing)",
            )
    if (work / folder / "PAUSE").exists():
        print("PAUSED at a frame boundary. Resume only when requested.")


def blender_command(args, work, tail):
    exe = try_blender(args.blender)
    if not exe:
        raise RuntimeError(
            "Blender unavailable. Pass --blender PATH. Use --plan to list pending frames."
        )
    if tail[0] != "check":
        version = sp.check_output([exe, "--version"]).decode(errors="replace").splitlines()[0]
        if not re.search(r"\bBlender 4\.5\.", version):
            raise RuntimeError(
                "The shadow catcher compositor requires Blender 4.5 LTS. Got "
                + version
            )
    return [
        exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "-P",
        str(HERE / "tree.py"),
        "--",
        str(work),
        *tail,
    ]


def render(work, args):
    stage = args.action
    folder = safe_pass(args.passes)
    if (work / folder).is_symlink() or (work / folder).resolve().parent != work.resolve():
        raise ValueError("Use a regular frame directory")
    if stage == "status":
        display_status(work, folder, args.profile)
        return
    sol, sig = read_plan(work)
    need, edits = frame_groups(sol, stage)
    done, todo, _ = verify(work, folder, need, args.profile)
    samples, pct = PROFILE[args.profile]
    print(
        "Mode:",
        stage,
        "profile",
        args.profile,
        "frames:",
        len(need),
        "cached:",
        len(done),
        "missing:",
        len(todo),
        flush=True,
    )
    tail = [folder, str(samples), str(pct), *intervals(todo)]
    if args.plan:
        print("Calibration signature:", sig)
        print(
            "Keep tree.py and capture.json unchanged in WORK for reproducible passes."
        )
        if todo:
            if args.device == "cpu":
                print("Set SPRING_DEVICE=CPU before running this command.")
            print(
                "blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P WORK/tree.py -- WORK",
                " ".join(tail),
            )
        else:
            print("No Cycles job required.")
        print("Pass directory for each .exr, .paper.exr and .json triplet", work / folder)
        print("Compose-only frames:", " ".join(intervals(edits)))
        return
    out = getattr(args, "output", None) or work / "results" / (folder + "-" + stage + ".mp4")
    if stage != "proof" and (
        out.suffix.lower() != ".mp4" or out.resolve().is_relative_to(HERE.parent)
    ):
        raise ValueError("Write the MP4 outside the installed skill")
    if stage != "proof" and out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new --output path.")
    if todo:
        if args.compose_only:
            raise ValueError("Missing render frames: " + " ".join(intervals(todo)))
        if (work / folder / "PAUSE").exists():
            raise ValueError("PAUSE present. No new work submitted.")
        env = os.environ.copy()
        if args.device == "cpu":
            env["SPRING_DEVICE"] = "CPU"
        else:
            env.pop("SPRING_DEVICE", None)
        sp.run(blender_command(args, work, tail), check=True, env=env)
        _, todo, _ = verify(work, folder, need, args.profile)
        if todo:
            raise RuntimeError(
                "Render stopped before all frames were complete. Resume this pass when appropriate."
            )

    def compose(ids, movie=None):
        cmd = [
            sys.executable,
            str(HERE / "compose.py"),
            str(work),
            folder,
            *intervals(ids),
            "--profile",
            args.profile,
        ]
        if movie:
            cmd += ["--movie", str(movie)]
        sp.run(cmd, check=True)

    extras = sorted(set(need) - set(edits))
    if extras:
        compose(extras)
    if stage == "proof":
        compose(edits)
    else:
        compose(edits, out)
    display_status(work, folder, args.profile)
    if stage != "proof":
        print("Movie:", out)
    print("Stills:", work / "edit" / folder)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare, calibrate and render a live-action branch-revival shot."
    )
    modes = parser.add_subparsers(dest="action", required=True)
    for name in [
        "doctor",
        "inspect",
        "frames",
        "locate",
        "register",
        "check",
        "proof",
        "preview",
        "render",
        "status",
    ]:
        p = modes.add_parser(name)
        if name != "doctor":
            p.add_argument("work", type=workspace)
        if name in ("doctor", "check", "proof", "preview", "render"):
            p.add_argument("--blender")
        if name == "inspect":
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
        if name in ("frames", "locate"):
            p.add_argument("ids", nargs="+")
        if name == "register":
            p.add_argument("--marks", type=Path)
            p.add_argument("--refine", action="store_true")
        if name in ("proof", "preview", "render", "status"):
            p.add_argument("--passes", default=DEFAULT_PASS)
            p.add_argument("--profile", choices=sorted(PROFILE), default="hd")
        if name in ("proof", "preview", "render"):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--plan", action="store_true")
            mode.add_argument("--compose-only", action="store_true")
            p.add_argument("--device", choices=["auto", "cpu"], default="auto")
            if name != "proof":
                p.add_argument("--output", type=Path)
    a = parser.parse_args()
    if a.action == "doctor":
        return check_tools(a)
    work = a.work
    if a.action == "inspect":
        inspect(work, a)
    elif a.action == "frames":
        frames(work, a.ids)
    elif a.action == "locate":
        from locate import suggest

        suggest(work, parse_ids(a.ids), img, store_image)
    elif a.action == "register":
        registration(work, a)
    elif a.action == "check":
        read_plan(work)
        sp.run(blender_command(a, work, ["check"]), check=True)
    else:
        render(work, a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, RuntimeError, KeyError, OSError, sp.CalledProcessError) as exc:
        raise SystemExit(f"branch-revival: {exc}") from exc

"""Single entry point for a real Blender Cycles shot. No downloaded or canned frames."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / "scripts" / "tree.py"
N = 283
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def log(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locate(custom):
    exe = custom or os.getenv("BLENDER_BIN") or shutil.which("blender")
    if exe and Path(exe).is_file():
        return str(Path(exe).resolve())
    if custom:
        raise ValueError("指定的 Blender 路径无效。")
    if sys.platform == "win32":
        for env in ("ProgramFiles", "LOCALAPPDATA"):
            if not os.getenv(env):
                continue
            for folder in ("Blender Foundation", "Programs/Blender Foundation"):
                apps = sorted(
                    (Path(os.environ[env]) / folder).glob("Blender */blender.exe"), reverse=True
                )
                if apps:
                    return str(apps[0])
        # Portable Windows installations are often outside Program Files.
        for drive in ("D:/", "C:/", "E:/"):
            for install in ("Soft", "Apps", "Program Files"):
                base = Path(drive) / install
                portable = base / "Blender" / "blender.exe"
                if portable.is_file():
                    return str(portable)
                if (base / "Blender Foundation").is_dir():
                    versions = sorted(
                        (base / "Blender Foundation").glob("Blender */blender.exe"), reverse=True
                    )
                    if versions:
                        return str(versions[0])
    if sys.platform == "darwin":
        exe = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if exe.is_file():
            return str(exe)
    raise RuntimeError("未找到 Blender，请指定已安装的 blender 可执行文件路径。")


def do_blender(exe, work, actions):
    env = os.environ.copy()
    cache = work / "temp"
    cache.mkdir(exist_ok=True)
    for k in ("TEMP", "TMP", "TMPDIR"):
        env[k] = str(cache)
    env.setdefault("SPRING_MIN", "6")
    env.setdefault("SPRING_NOISE", ".021")
    cmd = [
        exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "-P",
        str(TREE),
        "--",
        str(work),
        *map(str, actions),
    ]
    start = time.monotonic()
    recent = []
    with (work / "blender.log").open("a", encoding="utf8") as diary:
        with sp.Popen(
            cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, encoding="utf8", errors="replace", env=env
        ) as proc:
            for line in proc.stdout:
                diary.write(line)
                recent = (recent + [line])[-18:]
                if line.startswith(("SPRING_", "GEOMETRY", "Blender ", "Saved:", "USE_CPU")):
                    diary.flush()
                    if not line.startswith("SPRING_FILE"):
                        print(line.strip(), flush=True)
            status = proc.wait()
    if status:
        raise RuntimeError(
            "Blender 未完成，本次没有替代渲染。日志 "
            + str(work / "blender.log")
            + "\n"
            + "".join(recent)[-1100:]
        )
    log(stage="blender_done", elapsed=round(time.monotonic() - start, 2))


def parse_range(spec):
    parts = spec.split("-")
    if len(parts) > 2 or not all(v.isdecimal() for v in parts):
        raise ValueError("帧范围应为起始帧-结束帧")
    lo, hi = int(parts[0]), int(parts[-1])
    if not 0 <= lo <= hi < N:
        raise ValueError("帧号必须在 0 到 282 之间。")
    return lo, hi


def setup(a, work, source):
    import calibrate
    import compose
    import cv2
    import measure
    import movie
    import numpy as np
    import prepare

    if not compose.EXR_CV:
        import OpenEXR

        if not hasattr(OpenEXR, "File"):
            raise RuntimeError("缺少支持 EXR 的 OpenCV 或 OpenEXR 3.3 以上版本")
    cv2.setNumThreads(3)
    _, _, hdr = movie.probe(source)
    if not np.isfinite(a.start) or a.start < 0 or not 25 <= a.elevation <= 90:
        raise ValueError("检查起始时间或俯拍角度。")
    key = dict(
        video=digest(source),
        start=a.start,
        side=a.side,
        rest=a.rest,
        surface=a.surface,
        light=a.light,
        elevation=a.elevation,
        span=a.span,
    )
    pt = work / "capture.json"
    if pt.is_symlink():
        raise ValueError("请选择普通工作目录。")
    if pt.exists():
        old = json.loads(pt.read_text(encoding="utf8"))
        if old.get("input") != key:
            raise ValueError("该工作目录对应另一条实拍或机位。请用空目录。")
        return old, hdr
    frames = list(movie.stream(source, 640, hdr, round(a.start * 30), N))
    if len(frames) != N:
        raise ValueError("请留足 9.44 秒实拍，建议一口气拍 10 至 12 秒。")
    d = measure.analyze(frames, a.side, a.rest, a.surface, a.elevation, a.span)
    marks = calibrate.make_marks(d)
    try:
        cap = prepare.trajectory(marks)
        if cap["residual"] > 25:
            raise ValueError("相机重投影误差过大。")
    except (RuntimeError, ValueError, cv2.error) as exc:
        if d["surface"] == "desk":
            raise
        log(stage="surface_rejected", reason=str(exc))
        d = measure.analyze(frames, a.side, a.rest, "desk", a.elevation, a.span)
        marks = calibrate.make_marks(d)
        cap = prepare.trajectory(marks)
    if cap["residual"] > 28:
        raise ValueError("镜头透视变化太大。固定机位，重新拍摄。")
    y = cv2.cvtColor(d["still"], cv2.COLOR_BGR2GRAY)
    luma = float(np.percentile(y[55:320, 60:580], 74))
    exposure_gain = float(np.interp(luma, [25, 95, 155, 220, 255], [0.57, 0.78, 0.91, 1.0, 1.08]))
    ground = np.zeros(y.shape, "uint8")
    cv2.fillConvexPoly(ground, np.int32(d["quad"]), 255)
    px = cv2.erode(ground, np.ones((11, 11), "uint8")) > 0
    if px.sum() < 4500:
        px = ground > 0
    color = np.percentile(d["still"][px][:, ::-1], 54, axis=0) / 255.0
    cap["surface_rgb"] = np.clip(color**2.15 * 0.85 + 0.05, 0.055, 0.86).tolist()
    # Compare two patches at the same height on the supporting surface.
    # Limit the effect to the key's side, keeping its area broad and soft.
    mid = int(np.clip(np.median(np.nonzero(px)[1]), 130, 510))
    xx = np.arange(y.shape[1])[None, :]
    left = y[px & (xx < mid - 30)]
    right = y[px & (xx > mid + 30)]
    light = a.light
    if light == "auto":
        light = "left" if left.size and right.size and np.median(left) > np.median(right) + 5 else "right"
    cap["light_side"] = -1 if light == "left" else 1
    cap.update(
        input=key,
        surface=d["surface"],
        warm=d["warm"],
        beats=marks["beats"],
        moving=bool(d["moving"]),
        hands=d["segments"],
        approach=bool(d["gesture"]),
        exposure_gain=exposure_gain,
    )
    prepare.dump(work / "marks.json", marks)
    prepare.dump(pt, cap)
    return cap, hdr


def verify(work, tag, ids, a, pct):
    signature = hashlib.sha256((work / "capture.json").read_bytes() + TREE.read_bytes()).hexdigest()
    found = []
    for j in ids:
        stem = work / tag / ("%03d" % j)
        p = stem.with_suffix(".json")
        if not p.is_file():
            raise RuntimeError("渲染暂停或中断。保留已完成帧，继续时复用同一目录。")
        info = json.loads(p.read_text(encoding="utf8"))
        if (
            info.get("engine") != "CYCLES"
            or info["signature"] != signature
            or info["frame"] != j
            or info["samples"] != a.samples
            or info["pct"] != pct
            or info["geometry"]["vertices"] < 1
        ):
            raise RuntimeError("帧与当前场景或 Cycles 配置不一致 " + str(j))
        for ext, key in [(".exr", "sha256"), (".paper.exr", "paper_sha256")]:
            if digest(stem.with_suffix(ext)) != info[key]:
                raise RuntimeError("EXR 完整性检查失败 " + str(j))
        found.append(info)
    return found


def finish(source, hdr, work, tag, cap, lo, hi, width, out, a):
    import compose
    import movie
    import numpy as np

    os.chdir(work)
    compose.C = work
    compose.cal = cap
    encoder = movie.encoder()
    target = out.with_name(out.stem + ".partial.mp4")
    if out.exists() or target.exists():
        raise FileExistsError("交付文件已存在，请换一个名称。")
    cmd = [
        encoder,
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        str(width) + "x" + str(width * 9 // 16),
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-map_metadata",
        "-1",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "12",
        "-preset",
        "fast",
        "-g",
        "45",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(target),
    ]
    reader = movie.stream(source, width, hdr, round(30 * a.start), hi + 1)
    count = 0
    max_alpha = 0.0
    try:
        with sp.Popen(cmd, stdin=sp.PIPE) as proc:
            try:
                for j, im in enumerate(reader):
                    if j == 0:
                        compose.ORIGINAL = im
                    if j < lo:
                        continue
                    if j >= cap["show_frame"]:
                        film, meta = compose.get_rgba(tag, j)
                        max_alpha = max(max_alpha, float(np.max(film[:, :, 3])))
                        im = compose.integrate(im, film, meta)
                    proc.stdin.write(im.tobytes())
                    count += 1
                    if count % 60 == 0:
                        log(stage="composite", frames=count)
            finally:
                reader.close()
                proc.stdin.close()
            if proc.wait() or count != hi - lo + 1 or max_alpha < 0.03:
                raise RuntimeError("未得到完整、可见的 Cycles 渲染层。")
        checked = sp.check_output(
            [
                encoder,
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(target),
                "-map",
                "0:v:0",
                "-progress",
                "pipe:1",
                "-f",
                "null",
                "-",
            ]
        )
        counts = [int(s.split(b"=")[1]) for s in checked.splitlines() if s.startswith(b"frame=")]
        if not counts or counts[-1] != count:
            raise RuntimeError("成片帧数校验失败。")
        with target.open("rb") as src, out.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    finally:
        if target.is_file():
            target.unlink()
    return count


def main():
    p = argparse.ArgumentParser(description="逐帧制作枯木逢春，使用真实 Blender Cycles。")
    p.add_argument("video", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--blender")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--side", choices=("auto", "left", "right"), default="auto")
    p.add_argument("--light", choices=("auto", "left", "right"), default="auto")
    p.add_argument("--surface", choices=("auto", "desk"), default="auto")
    p.add_argument("--elevation", type=float, default=42.0)
    p.add_argument("--span", type=float)
    p.add_argument("--rest", action="store_true")
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--frames", default="0-282")
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--measure", action="store_true")
    a = p.parse_args()
    source = a.video.resolve()
    work = a.work.resolve()
    if not source.is_file() or source.suffix.lower() not in (".mp4", ".mov", ".m4v"):
        raise ValueError("请指定横屏 MP4 或 MOV 实拍文件。")
    if work.is_relative_to(ROOT) or source.is_relative_to(ROOT) or source.is_relative_to(work):
        raise ValueError("原片、技能目录与新工作目录请分开存放。")
    if not 1 <= a.samples <= 4096:
        raise ValueError("采样数超出范围。")
    lo, hi = parse_range(a.frames)
    full = lo == 0 and hi == N - 1 and not a.preview
    out = (a.output or work / ("枯木逢春.mp4" if full else f"试渲_{lo}_{hi}.mp4")).resolve()
    if out.is_relative_to(ROOT) or out.suffix.lower() != ".mp4" or (not a.measure and out.exists()):
        raise ValueError("请使用技能目录外新的 MP4 文件名。")
    if work.exists() and any(work.iterdir()) and not (work / "capture.json").exists():
        raise ValueError("请指定空工作目录或上次同一任务使用的工作目录。")
    work.mkdir(exist_ok=True, parents=True)
    exe = locate(a.blender) if not a.measure else None
    cap, hdr = setup(a, work, source)
    log(
        stage="measured",
        surface=cap["surface"],
        beats=cap["beats"],
        entry=cap["show_frame"],
        moving=cap["moving"],
        second_hand=cap["approach"],
        residual=round(cap["residual"], 2),
        work=str(work),
    )
    if a.measure:
        log(status="measured_only")
        return
    if not cap["approach"] and not a.rest:
        log(warning="未检出第二次伸手，按落点时间自动安排躲闪。")
    first = max(lo, cap["show_frame"])
    if first > hi:
        raise ValueError("试渲区间内尚未进入画面。")
    pct = 25 if a.preview else 50
    tag = f"cycles_{pct}_{a.samples}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.snapshot:
        snap = work / "枝叶停稳.blend"
        if not snap.exists():
            do_blender(exe, work, ["save", cap["beats"]["settle"], str(snap)])
    log(stage="rendering", engine="CYCLES", first=first, last=hi, samples=a.samples)
    do_blender(exe, work, [tag, a.samples, pct, f"{first}-{hi}"])
    rows = verify(work, tag, range(first, hi + 1), a, pct)
    count = finish(source, hdr, work, tag, cap, lo, hi, pct * 3840 // 100, out, a)
    report = dict(
        status="ready" if full else "proof",
        file=str(out),
        fps=30,
        frames=count,
        audio=False,
        render_frames=len(rows),
        hardware=rows[-1]["hardware"],
        engine=rows[-1]["engine"],
        blender=rows[-1]["blender"],
        max_vertices=max(x["geometry"]["vertices"] for x in rows),
        render_seconds=round(sum(x["seconds"] for x in rows), 2),
        sha256=digest(out),
    )
    (work / (tag + f"_{lo}_{hi}.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    log(**report)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - structured error for the calling agent
        log(status="needs_attention", reason=str(exc) or type(exc).__name__)
        sys.exit(2)

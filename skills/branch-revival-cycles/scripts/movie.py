"""Local video I/O. Keep the user's files separate from the packaged assets."""

import shutil
import subprocess as sp

import numpy as np


def encoder():
    tool = shutil.which("ffmpeg")
    if not tool:
        try:
            import imageio_ffmpeg

            tool = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if not tool:
        raise RuntimeError("本地还缺 FFmpeg。请安装 imageio-ffmpeg 或使用包含 ffmpeg 的环境。")
    return tool


def probe(path):
    import re

    txt = sp.run(
        [
            encoder(),
            "-hide_banner",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
        ],
        check=False,  # FFmpeg reports a nonzero exit when probing with no output.
        capture_output=True,
    ).stderr.decode(errors="replace")
    info = next((l for l in txt.splitlines() if "Video:" in l and "attached pic" not in l), "")
    hdr = "arib-std-b67" in info or "smpte2084" in info
    size = re.search(r"\b([1-9]\d{2,4})x([1-9]\d{2,4})\b", info)
    if not size:
        raise ValueError("不能读取视频。请提供相机拍摄的横屏 MP4 或 MOV。")
    w, h = map(int, size.groups())
    if re.search(r"rotation of -?(90|270)\.", txt):
        w, h = h, w
    if not 1.745 < w / h < 1.8:
        raise ValueError("需要 16:9 横屏实拍。请先确认裁成横屏仍可见手势和落点。")
    return w, h, hdr


def stream(path, width, hdr, start=0, n=360):
    height = width * 9 // 16
    filters = "fps=30,"
    if hdr:
        if width < 1000:
            filters += f"scale={width}:{height}:flags=area,"
        filters += "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=limited,format=yuv444p10le,"
    filters += f"scale={width}:{height}:flags=bicubic:in_color_matrix=bt709,format=bgr24"
    cmd = [
        encoder(),
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "4",
        "-filter_threads",
        "4",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        filters,
        "-frames:v",
        str(n + start),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    size = width * height * 3
    with sp.Popen(cmd, stdout=sp.PIPE, bufsize=2**20) as proc:
        try:
            for i in range(start + n):
                b = proc.stdout.read(size)
                if not b:
                    break
                if len(b) != size:
                    raise RuntimeError("视频帧不完整，请换相机原片重试。")
                if i >= start:
                    yield np.frombuffer(b, dtype=np.uint8).reshape(height, width, 3)
            if proc.wait():
                raise RuntimeError(
                    "视频转码失败。若原片为 HDR，请用带 zscale 和 tonemap 的 FFmpeg，或拍摄 SDR 视频。"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()

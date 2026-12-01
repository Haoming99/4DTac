"""ffmpeg encoders matching the flexpi reference writer flag-for-flag
(plus `-threads FFMPEG_THREADS` so 16 render workers do not flood the CPU)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import constants as C


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_rgb(frames: np.ndarray, out_path: Path, fps: int = C.FPS,
               crf: int = C.RGB_CRF, gop: int = C.RGB_GOP) -> None:
    assert frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[-1] == 3
    n, h, w, _ = frames.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-framerate", str(fps), "-i", "-",
           "-c:v", C.RGB_CODEC, "-pix_fmt", C.RGB_PIX_FMT,
           "-g", str(gop), "-crf", str(crf), "-threads", str(C.FFMPEG_THREADS), str(out_path)]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(),
                          capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rgb encode failed: {proc.stderr.decode(errors='replace')[:2000]}")


def encode_depth(depth_mm: np.ndarray, out_path: Path, fps: int = C.FPS) -> None:
    assert depth_mm.dtype == np.uint16 and depth_mm.ndim == 3
    n, h, w = depth_mm.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "gray16le", "-s", f"{w}x{h}",
           "-framerate", str(fps), "-i", "-",
           *C.DEPTH_CODEC_ARGS, "-pix_fmt", "gray16le", "-threads", str(C.FFMPEG_THREADS),
           str(out_path)]
    payload = np.ascontiguousarray(depth_mm, dtype="<u2").tobytes()
    proc = subprocess.run(cmd, input=payload, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"depth encode failed: {proc.stderr.decode(errors='replace')[:2000]}")


def encode_demo(frames: np.ndarray, out_path: Path, fps: int = C.FPS) -> None:
    """Review clips: h264 crf 28, normal GOP."""
    assert frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[-1] == 3
    n, h, w, _ = frames.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-framerate", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(C.DEMO_CRF),
           "-threads", str(C.FFMPEG_THREADS),
           "-movflags", "+faststart", str(out_path)]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(),
                          capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"demo encode failed: {proc.stderr.decode(errors='replace')[:2000]}")


def decode_depth(path: Path) -> np.ndarray:
    """FFV1 gray16le round-trip decode (same as flexpi's pyav path)."""
    import av
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="gray16le"))
    return np.stack(frames)


def count_frames(path: Path) -> int:
    import av
    n = 0
    with av.open(str(path)) as container:
        for _ in container.decode(video=0):
            n += 1
    return n

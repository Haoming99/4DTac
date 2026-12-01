"""RealSense colour capture and the training crop.

The twin rendered each 512x512 view with a pinhole whose field of view is the 720x720 square of the 1280x720 colour
frame centred on the principal point. On the real frame that square is cropped at (x0, y0) = (round(cx - 360),
round(cy - 360)); rows that fall below the frame (the principal point sits a few pixels below the centre) are filled by
replicating the last row, which keeps every object at its training pixel position. The square is then resized to
512x512 with INTER_AREA. Frames are true RGB.
"""
from __future__ import annotations

import threading
import time

import numpy as np

SIDE, RES = 720, 512


def crop_window(cx: float, cy: float) -> tuple[int, int]:
    return int(round(cx - SIDE / 2)), int(round(cy - SIDE / 2))


def crop512(frame_rgb: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    import cv2
    x0, y0 = window
    H, W = frame_rgb.shape[:2]
    if not (0 <= x0 and x0 + SIDE <= W and 0 <= y0 < H):
        raise ValueError(f"crop window {window} does not fit a {W}x{H} frame")
    sq = frame_rgb[y0:y0 + SIDE, x0:x0 + SIDE]
    if sq.shape[0] < SIDE:
        sq = np.concatenate([sq, np.repeat(sq[-1:], SIDE - sq.shape[0], axis=0)], axis=0)
    return cv2.resize(np.ascontiguousarray(sq), (RES, RES), interpolation=cv2.INTER_AREA)


class RealSenseCamera:
    """One D435 colour stream (1280x720) read on a background thread; `latest()` -> (t_host, rgb uint8)."""

    def __init__(self, serial: str | None, width: int = 1280, height: int = 720, fps: int = 30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        prof = self.pipe.start(cfg)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.cx, self.cy = float(intr.ppx), float(intr.ppy)
        self.window = crop_window(self.cx, self.cy)
        self._lock, self._frame, self._t = threading.Lock(), None, 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            fs = self.pipe.wait_for_frames(1000)
            c = fs.get_color_frame()
            if c:
                with self._lock:
                    self._frame, self._t = np.asanyarray(c.get_data()).copy(), time.monotonic()

    def latest(self, max_age_s: float = 0.2) -> np.ndarray:
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            with self._lock:
                if self._frame is not None and time.monotonic() - self._t <= max_age_s:
                    return self._frame.copy()
            time.sleep(0.005)
        raise TimeoutError("no fresh colour frame")

    def crop(self) -> np.ndarray:
        return crop512(self.latest(), self.window)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.pipe.stop()

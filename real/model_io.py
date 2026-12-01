"""Policy-side input/output helpers for the real-robot policy server.

The functions here reproduce the training-time preprocessing of the twin datasets so that live observations reach
the model exactly as the training samples did:

* RGB: the 512x512 true-RGB crops of `cam_high` and `cam_left_wrist` go through one x264 single-I-frame round trip
  (the training videos were x264-encoded), are resized to 256x320 and then to each layout slot (float, bilinear +
  antialias, as `RobotVideoDataset` + `FlexPiProcessor`), mapped to [-1, 1] and composed on the T-shaped 448x512 canvas;
  the missing `cam_right_wrist` slot is a constant -1 image.
* Depth: uint16 millimetres on the 512x512 crops, sampled to 256x320 (head) / 224x224 (wrist) with the loader's
  endpoint nearest-neighbour index gather; `cam_right_wrist` = zeros.
* Intrinsics: the crops' K rescaled to the depth grids with the loader's endpoint convention.
* State: 8-D, z-scored with the run's dataset statistics, clamped and scattered to the 32-D proprio by the processor.
* Actions: the processor chain in reverse -> [T, 7] in raw units.

The per-camera resize, proprio normalisation and action de-normalisation are the same as in
`flexpi/experiments/libero/eval_libero_single.py`; they are repeated here so that the server does not import the
LIBERO simulator.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

RES = 512
LAYOUT_NAME = "tshape_libero_2cam_448x512"
SLOT_KEY_MAP = {"slot_top": "cam_left_wrist", "slot_bl": "cam_high", "slot_br": "cam_right_wrist"}
SLOT_ORDER = ("cam_left_wrist", "cam_high", "cam_right_wrist")        # layout.cam_slots() order (K stack order)
DEPTH_HW = {"cam_high": (256, 320), "cam_left_wrist": (224, 224)}       # depth grids of the data config
COMPOSITE_HW = (448, 512)
INTERMEDIATE_HW = (256, 320)
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
CONTEXT_LEN = 128
TEXT_CACHE_SUFFIX = ".t5_len{n}.wan22ti2v5b.pt"


# ------------------------------------------------------------------------------------------------------------------
# codec
# ------------------------------------------------------------------------------------------------------------------
def h264_roundtrip(img: np.ndarray, crf: int) -> np.ndarray:
    """[H, W, 3] uint8 -> the same frame after one x264 encode/decode (preset medium, yuv420p, single I-frame)."""
    import av
    if img.dtype != np.uint8 or img.ndim != 3:
        raise TypeError(f"expected uint8 [H, W, 3], got {img.dtype} {img.shape}")
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = img.shape[1], img.shape[0], "yuv420p"
        s.options = {"crf": str(int(crf)), "preset": "medium"}
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")):
            c.mux(p)
        for p in s.encode():
            c.mux(p)
    buf.seek(0)
    with av.open(buf) as c:
        return next(iter(c.decode(video=0))).to_ndarray(format="rgb24")


# ------------------------------------------------------------------------------------------------------------------
# RGB, depth, intrinsics
# ------------------------------------------------------------------------------------------------------------------
def per_cam_float_tensor(img_u8: np.ndarray, target_hw, device, dtype) -> torch.Tensor:
    """uint8 [H, W, 3] -> [1, 3, h, w] in [-1, 1]: /255, bilinear+antialias to 256x320, then to the slot size."""
    t = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).contiguous().to(torch.float32) / 255.0
    if tuple(t.shape[-2:]) != INTERMEDIATE_HW:
        t = TF.resize(t, size=list(INTERMEDIATE_HW), interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    if tuple(target_hw) != INTERMEDIATE_HW:
        t = TF.resize(t, size=[int(target_hw[0]), int(target_hw[1])], interpolation=TF.InterpolationMode.BILINEAR,
                      antialias=True)
    return (t * 2.0 - 1.0).unsqueeze(0).to(device=device, dtype=dtype)


class Layout:
    """The trained T-shaped composite layout (flexpi.composite_layouts)."""

    def __init__(self):
        from flexpi.composite_layouts import get_layout
        from flexpi.per_cam_compose import compose_from_per_cam
        self.layout = get_layout(LAYOUT_NAME)
        self.compose = compose_from_per_cam
        assert tuple(self.layout.composite_hw) == COMPOSITE_HW, self.layout.composite_hw
        assert tuple(SLOT_KEY_MAP[s.key] for s in self.layout.cam_slots()) == SLOT_ORDER

    def rgb_tensors(self, cam_high: np.ndarray, cam_wrist: np.ndarray, device, dtype):
        """512x512 crops -> (composite [1, 3, 448, 512], per_cam {name: [1, 3, h, w]})."""
        for a in (cam_high, cam_wrist):
            if a.dtype != np.uint8 or a.shape != (RES, RES, 3):
                raise ValueError(f"RGB crops must be uint8 [{RES}, {RES}, 3], got {a.dtype} {a.shape}")
        phys = {"cam_high": cam_high, "cam_left_wrist": cam_wrist}
        per_cam = {}
        for name, (h, w) in self.layout.resolved_per_cam_hw(SLOT_KEY_MAP).items():
            if name in phys:
                per_cam[name] = per_cam_float_tensor(phys[name], (h, w), device, dtype)
            else:
                per_cam[name] = torch.full((1, 3, h, w), -1.0, device=device, dtype=dtype)
        comp = self.compose({k: v.unsqueeze(2) for k, v in per_cam.items()}, self.layout,
                            slot_key_map=SLOT_KEY_MAP).squeeze(2)
        return comp, per_cam


def depth_tensors(depth_high_mm: np.ndarray, depth_wrist_mm: np.ndarray, device) -> dict:
    """uint16 [512, 512] mm x2 -> per_cam_depth {cam: [1, 1, h, w] int32 mm}."""
    out = {}
    for name, arr in (("cam_high", depth_high_mm), ("cam_left_wrist", depth_wrist_mm)):
        if arr.dtype != np.uint16 or arr.shape != (RES, RES):
            raise ValueError(f"{name}: depth must be uint16 [{RES}, {RES}], got {arr.dtype} {arr.shape}")
        h, w = DEPTH_HW[name]
        t = torch.from_numpy(np.ascontiguousarray(arr).astype(np.int32))
        ys = torch.linspace(0, t.shape[0] - 1, h).round().long()
        xs = torch.linspace(0, t.shape[1] - 1, w).round().long()
        out[name] = t[ys[:, None], xs[None, :]].reshape(1, 1, h, w).to(device)
    out["cam_right_wrist"] = torch.zeros_like(out["cam_high"])
    return out


def K_to_grid(K: dict, hw) -> np.ndarray:
    """Crop intrinsics {fx, fy, cx, cy, width, height} -> 3x3 at the depth grid `hw` (endpoint convention)."""
    h, w = hw
    W, H = float(K["width"]), float(K["height"])
    sx = (w - 1) / (W - 1) if W > 1 else 1.0
    sy = (h - 1) / (H - 1) if H > 1 else 1.0
    return np.array([[K["fx"] * sx, 0.0, K["cx"] * sx], [0.0, K["fy"] * sy, K["cy"] * sy], [0.0, 0.0, 1.0]], np.float32)


def intrinsics_stack(intrinsics: dict) -> np.ndarray:
    """camera_intrinsics.json -> [3, 3, 3] float32 in slot order (cam_right_wrist = identity)."""
    by = {"cam_high": K_to_grid(intrinsics["cam_high"], DEPTH_HW["cam_high"]),
          "cam_left_wrist": K_to_grid(intrinsics["cam_left_wrist"], DEPTH_HW["cam_left_wrist"]),
          "cam_right_wrist": np.eye(3, dtype=np.float32)}
    return np.stack([by[n] for n in SLOT_ORDER]).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------
# state, actions
# ------------------------------------------------------------------------------------------------------------------
def normalize_proprio(state8: np.ndarray, processor) -> torch.Tensor:
    """8-D state -> normalised, merged proprio [1, D] (the processor's forward chain)."""
    key = processor.shape_meta["state"][0]["key"]
    b = {"state": {key: torch.as_tensor(np.asarray(state8, np.float32), dtype=torch.float32).unsqueeze(0)}}
    b = processor.action_state_transform(b)
    b = processor.normalizer.forward(b)
    return processor.action_state_merger.forward(b)["state"]


def denormalize_action(action: torch.Tensor, processor) -> np.ndarray:
    """Model output [B, T, D] (normalised, merged) -> [B, T, 7] raw actions (the processor's chain in reverse)."""
    if action.ndim == 2:
        action = action.unsqueeze(0)
    key = processor.shape_meta["action"][0]["key"]
    action = action.to(dtype=torch.float32, device="cpu")
    merger = processor.action_state_merger
    batch = {"action": action}
    state_dim = getattr(merger, "state_target_dim", None) or getattr(merger, "total_dim", None)
    if state_dim is not None:      # the merger and normaliser also walk "state": pass a dummy, discarded
        batch["state"] = torch.zeros(action.shape[0], action.shape[1], int(state_dim), dtype=action.dtype)
    batch = merger.backward(batch)
    batch = processor.normalizer.backward(batch)
    if processor.action_state_transforms is not None:
        for trans in reversed(processor.action_state_transforms):
            batch = trans.backward(batch)
    return batch["action"][key].numpy()


def action_inpaint_tensors(prefix_raw7, processor, horizon: int, channels: int, device) -> dict:
    """Real-time chunking: the D actions [D, 7] (raw units) the robot will execute before a new chunk can take over
    -> infer_action's action_inpaint {"target", "mask"} [1, horizon, channels] in the model's normalised space."""
    pre = np.asarray(prefix_raw7, np.float32)
    if pre.ndim != 2 or pre.shape[1] != 7 or not (1 <= len(pre) < horizon) or not np.isfinite(pre).all():
        raise ValueError(f"action_prefix must be finite [D, 7] with 1 <= D < {horizon}, got {pre.shape}")
    key = processor.shape_meta["action"][0]["key"]

    def merged(a):
        b = {"action": {key: torch.as_tensor(a, dtype=torch.float32)},
             "state": {m["key"]: torch.zeros((len(a), int(m["raw_shape"])), dtype=torch.float32)
                       for m in processor.shape_meta["state"]}}
        b = processor.action_state_transform(b)
        b = processor.normalizer.forward(b)
        return processor.action_state_merger.forward(b)["action"]

    tgt = merged(pre)
    active = (merged(np.zeros_like(pre)) != merged(np.full_like(pre, 0.1))).any(dim=0)
    if tgt.shape[-1] != channels or int(active.sum()) != 7:
        raise ValueError(f"action prefix merged to {tuple(tgt.shape)} with {int(active.sum())} active channels")
    target = torch.zeros((1, horizon, channels), dtype=torch.float32)
    mask = torch.zeros((1, horizon, channels), dtype=torch.bool)
    target[0, :len(pre)] = tgt
    mask[0, :len(pre)] = active
    return {"target": target.to(device), "mask": mask.to(device)}


# ------------------------------------------------------------------------------------------------------------------
# text
# ------------------------------------------------------------------------------------------------------------------
def text_cache_file(cache_dir, task: str, context_len: int = CONTEXT_LEN) -> Path:
    h = hashlib.sha256(DEFAULT_PROMPT.format(task=task).encode("utf-8")).hexdigest()
    return Path(cache_dir) / (h + TEXT_CACHE_SUFFIX.format(n=context_len))


def load_text_context(cache_dir, task: str, context_len: int = CONTEXT_LEN):
    """-> (context [128, 4096], mask [128] all True): the cached umT5 context with pad rows zeroed, as in training."""
    p = text_cache_file(cache_dir, task, context_len)
    if not p.exists():
        raise FileNotFoundError(f"no cached text context for task {task!r} ({p.name}) in {cache_dir}")
    payload = torch.load(p, map_location="cpu")
    ctx, mask = payload["context"].clone(), payload["mask"].bool()
    if ctx.shape[0] != context_len or mask.shape[0] != context_len:
        raise ValueError(f"{p}: context length {ctx.shape[0]} != {context_len}")
    ctx[~mask] = 0.0
    return ctx, torch.ones_like(mask)

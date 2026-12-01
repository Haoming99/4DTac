"""[moge_tac] MoGe-3 token worker: runs scripts/tactile/libero_moge_cache.py in its own MoGe env.

MoGe-3's refinement (Sparse3DUNet -> flex_gemm triton kernels) needs triton >= 3.4, the LIBERO eval env pins
torch 2.7.1 / triton 3.3.1 / numpy 1.26. So the token computation runs here, in the env the cache was built in
(numpy 2.2, triton 3.6, MoGe commit 74fbce0; scripts/eval/libero/envs/moge_env.txt), as a child process of the eval
worker, on the same GPU. Everything numeric is libero_moge_cache's own code (Moge, unmirror, episode_tokens and,
through it, scripts/tactile/build_moge_cache.py); this file only moves bytes.

Protocol on stdin/stdout: frames of <u64 little-endian length><payload>. A request is a JSON header frame followed by
three .npy frames (agentview disk-convention RGB [512,512,3] u8, wrist RGB likewise, pose [14] f32); the header holds
scale, unmirror, T_base_agentview, T_hand_wrist. The reply is a JSON header frame (+ one .npy frame [2,2,196,7] f16
when ok). Any stray print goes to stderr.
"""
import importlib.util
import io
import json
import os
import struct
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(os.environ.get("MOGE_TAC_SCRIPTS_DIR", Path(__file__).resolve().parents[3] / "scripts" / "tactile"))


def load_lm():
    # av / pyarrow are imported at module level by libero_moge_cache.py but only used by its dataset readers
    # (decode, suite_index), which are never called here; the MoGe env does not ship them.
    for name in ("av", "pyarrow", "pyarrow.parquet"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.ModuleType(name)
    if "pyarrow" in sys.modules and not hasattr(sys.modules["pyarrow"], "parquet"):
        sys.modules["pyarrow"].parquet = sys.modules["pyarrow.parquet"]
    spec = importlib.util.spec_from_file_location("libero_moge_cache", str(SCRIPTS_DIR / "libero_moge_cache.py"))
    LM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LM)
    return LM


def _read_exact(f, n):
    b = bytearray()
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            raise EOFError
        b += c
    return bytes(b)


def recv(f):
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n)


def send(f, b):
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def a2b(a):
    bio = io.BytesIO()
    np.save(bio, np.ascontiguousarray(a), allow_pickle=False)
    return bio.getvalue()


def b2a(b):
    return np.load(io.BytesIO(b), allow_pickle=False)


def main():
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)                                   # prints from MoGe / imports go to stderr
    inp = os.fdopen(0, "rb", buffering=0)
    ckpt = os.environ["MOGE_TAC_CKPT"]
    LM = load_lm()
    moge = LM.Moge(ckpt, "cuda:0", 16)
    import torch
    send(out, json.dumps({"ready": True, "torch": torch.__version__, "numpy": np.__version__,
                          "lm": str(SCRIPTS_DIR / "libero_moge_cache.py"), "bmc": str(LM.B.__file__ if hasattr(LM.B, "__file__") else "")}).encode())
    while True:
        try:
            hdr = json.loads(recv(inp))
        except EOFError:
            return
        try:
            fa, fw, pose = b2a(recv(inp)), b2a(recv(inp)), b2a(recv(inp))
            t0 = time.perf_counter()
            fa, fw = fa[None], fw[None]
            if hdr.get("unmirror", True):
                fa, fw = LM.unmirror(fa), LM.unmirror(fw)
            g = {"T_base_agentview": np.asarray(hdr["T_base_agentview"]), "T_hand_wrist": np.asarray(hdr["T_hand_wrist"])}
            tok = LM.episode_tokens(fa, fw, np.asarray(pose, np.float32)[None], g, float(hdr["scale"]), moge)[0]
            torch.cuda.synchronize()
            send(out, json.dumps({"ok": True, "t": time.perf_counter() - t0}).encode())
            send(out, a2b(tok))
        except Exception:
            send(out, json.dumps({"ok": False, "err": traceback.format_exc()}).encode())


if __name__ == "__main__":
    main()

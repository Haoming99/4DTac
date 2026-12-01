"""msgpack encoding of request / reply dicts with numpy arrays (shared by policy_server.py and client.py).

Arrays become {"__nd__": 1, "dtype", "shape", "data": raw bytes} (C-order). Everything else must be
msgpack-native (str, int, float, bool, None, list, dict). bf16 torch tensors are converted by the caller.
"""
from __future__ import annotations

import numpy as np

try:
    import msgpack
except ImportError as e:  # pragma: no cover
    raise ImportError("pip install msgpack") from e


def _enc(o):
    if isinstance(o, np.ndarray):
        a = np.ascontiguousarray(o)
        return {"__nd__": 1, "dtype": a.dtype.str, "shape": list(a.shape), "data": a.tobytes()}
    if isinstance(o, (np.generic,)):
        return o.item()
    raise TypeError(f"cannot serialize {type(o)}")


def _dec(o):
    if "__nd__" in o:
        return np.frombuffer(o["data"], dtype=np.dtype(o["dtype"])).reshape(o["shape"]).copy()
    return o


def pack(obj) -> bytes:
    return msgpack.packb(obj, default=_enc, use_bin_type=True)


def unpack(b: bytes):
    return msgpack.unpackb(b, object_hook=_dec, raw=False, strict_map_key=False)

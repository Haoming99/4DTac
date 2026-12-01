"""ZeroMQ client of policy_server.py (REQ socket, msgpack frames; see wire.py)."""
from __future__ import annotations

import time

import zmq

from wire import pack, unpack


class PolicyClient:
    def __init__(self, endpoint: str = "tcp://127.0.0.1:5565", timeout_s: float = 60.0):
        self.endpoint, self.timeout_s = endpoint, float(timeout_s)
        self.ctx = zmq.Context.instance()
        self.sock = None
        self._connect()

    def _connect(self):
        if self.sock is not None:
            self.sock.close(linger=0)
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, int(self.timeout_s * 1000))
        self.sock.setsockopt(zmq.SNDTIMEO, int(self.timeout_s * 1000))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.endpoint)

    def request(self, msg: dict) -> dict:
        t0 = time.perf_counter()
        try:
            self.sock.send(pack(msg))
            rep = unpack(self.sock.recv())
        except zmq.error.Again:
            self._connect()                     # a REQ socket cannot be reused after a timeout
            raise TimeoutError(f"policy server {self.endpoint} did not answer within {self.timeout_s}s")
        rep["t_round_trip_s"] = time.perf_counter() - t0
        if not rep.get("ok", False):
            raise RuntimeError(f"policy server error: {rep.get('error')}\n{rep.get('traceback', '')}")
        return rep

    def ping(self) -> dict:
        return self.request({"type": "ping"})

    def info(self) -> dict:
        return self.request({"type": "info"})

    def infer(self, **obs) -> dict:
        return self.request({"type": "infer", **obs})

    def close(self):
        self.sock.close(linger=0)

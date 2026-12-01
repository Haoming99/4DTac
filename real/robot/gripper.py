"""Robotiq 2F-85 through the UR URCap socket server (port 63352, plain-text SET / GET).

    request "SET VAR VALUE\\n" -> "ack";  request "GET VAR\\n" -> "VAR VALUE"
    ACT activate, GTO go-to, FOR force 0-255, SPE speed 0-255, POS position register (0 open .. 255 closed),
    STA status (3 = active), OBJ object detection, FLT fault code.
"""
from __future__ import annotations

import socket
import threading
import time


class RobotiqSocket:
    def __init__(self, host: str, port: int = 63352, timeout: float = 2.0, speed: int = 128, force: int = 120):
        self.host, self.port, self.timeout = host, int(port), float(timeout)
        self.speed, self.force = int(speed), int(force)
        self._sock = None
        self._lock = threading.Lock()
        self.last_cmd = None

    def connect(self):
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)

    def disconnect(self):
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _send(self, msg: str) -> str:
        with self._lock:
            self._sock.sendall((msg + "\n").encode("ascii"))
            return self._sock.recv(1024).decode("ascii").strip()

    def set_var(self, var: str, value: int) -> bool:
        # one variable per message: some URCap versions apply only the first variable of a multi-variable SET
        return self._send(f"SET {var.upper()} {int(value)}").lower().startswith("ack")

    def get_var(self, var: str) -> int:
        name, val = self._send(f"GET {var.upper()}").split()
        assert name.upper() == var.upper(), name
        return int(val)

    def activate(self, timeout: float = 10.0) -> bool:
        if self.get_var("STA") == 3:
            return True
        self.set_var("ACT", 0)
        time.sleep(0.2)
        self.set_var("ACT", 1)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.get_var("STA") == 3:
                return True
            time.sleep(0.1)
        return False

    def configure(self):
        self.set_var("SPE", self.speed)
        self.set_var("FOR", self.force)

    def get_pos(self) -> int:
        return self.get_var("POS")

    def move(self, register: int):
        register = int(min(255, max(0, register)))
        if register != self.last_cmd:
            self.set_var("POS", register)
            self.set_var("GTO", 1)
            self.last_cmd = register

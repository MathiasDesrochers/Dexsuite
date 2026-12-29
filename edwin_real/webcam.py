"""One camera read as a plain webcam, through Linux's own video calls (V4L2): the RealSense's colour and the wide one alike.

    with Webcam("/dev/video6", (1280, 720), 15, "YUYV") as cam:
        f = cam.frame(1.0)          # Frame, or None if none came within a second: it never waits longer
        rgb = f.rgb()

Why not RealSense's library: colour doesn't need it, this reads the fifth camera too, and it needs no root and no package.
Tried on two real cameras on franka2, 29 Dec 2026: both ways gave 15 frames a second at 1280 x 720 with none missing.

A frame's ``t`` is when its first bytes reached the PC, on ``time.monotonic``'s clock. Its light was gathered a little
before that (``cameras.LATE`` allows for it).
"""

from __future__ import annotations

import errno
import io
import mmap
import os
import select
import struct
from dataclasses import dataclass

import numpy as np

CAPTURE, MMAP = 1, 1                         # V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_MEMORY_MMAP
BUFFERS = 6                                  # at 15 frames/s: 0.4 s before a frame is lost to a busy PC
BROKEN = 0x40                                # V4L2_BUF_FLAG_ERROR: part of the frame didn't come

# The camera's settings, by V4L2's numbers
CONTROLS = {"gain": 0x00980913, "white_balance_auto": 0x0098090C, "white_balance": 0x0098091A, "mains": 0x00980918,
            "exposure_auto": 0x009A0901, "exposure": 0x009A0902, "slower_when_dark": 0x009A0903}
BY_HAND, BY_ITSELF = 1, 3                    # exposure_auto


class CameraError(RuntimeError):
    """The camera or the link to it said no."""


class Busy(CameraError):
    """Another program is using it."""


class Gone(CameraError):
    """It isn't plugged in any more."""


def _io(way: int, number: int, size: int) -> int:
    return way << 30 | size << 16 | ord("V") << 8 | number


_CAP, _ENUM = _io(2, 0, 104), _io(3, 2, 64)
_S_FMT, _REQ, _QUERY, _QBUF, _DQBUF = _io(3, 5, 208), _io(3, 8, 20), _io(3, 9, 88), _io(3, 15, 88), _io(3, 17, 88)
_ON, _OFF, _S_PARM = _io(1, 18, 4), _io(1, 19, 4), _io(3, 22, 204)
_G_CTRL, _S_CTRL = _io(3, 27, 8), _io(3, 28, 8)


@dataclass
class Frame:
    t: float                     # s, time.monotonic
    n: int                       # the camera's count
    raw: bytes
    fourcc: str
    size: tuple                  # (wide, high)

    def rgb(self) -> np.ndarray:
        """(high, wide, 3), 0 to 255."""
        return to_rgb(self.raw, self.fourcc, self.size)


def to_rgb(raw: bytes, fourcc: str, size: tuple) -> np.ndarray:
    w, h = size
    if fourcc == "MJPG":
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"))
    a = np.frombuffer(raw, np.uint8)
    if fourcc == "RGB3":
        return a.reshape(h, w, 3).copy()
    if fourcc != "YUYV":
        raise CameraError(f"pictures in {fourcc}: this code doesn't read them")
    a = a.reshape(h, w // 2, 4).astype(np.int32)                     # two pixels: y0 u y1 v
    y = 298 * (a[..., (0, 2)] - 16) + 128
    u, v = a[..., 1:2] - 128, a[..., 3:4] - 128
    out = np.stack([y + 409 * v, y - 100 * u - 208 * v, y + 516 * u], axis=-1) >> 8
    return np.clip(out, 0, 255).astype(np.uint8).reshape(h, w, 3)


def formats(dev: str) -> list[str]:
    """The kinds of picture a video device gives, without starting it."""
    import fcntl

    fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
    try:
        out = []
        for i in range(32):
            b = bytearray(struct.pack("II56x", i, CAPTURE))
            try:
                fcntl.ioctl(fd, _ENUM, b)
            except OSError:
                break
            out.append(bytes(b[44:48]).decode("ascii", "replace"))
        return out
    finally:
        os.close(fd)


class Webcam:
    def __init__(self, dev: str, size: tuple, fps: int, fourcc: str):
        self.dev, self.size, self.fps, self.fourcc = dev, tuple(size), fps, fourcc
        self._maps: list = []
        self._running = False
        try:
            self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        except OSError as e:
            raise _plain(e, dev) from e
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def _call(self, what: int, b: bytearray) -> bytearray:
        import fcntl

        try:
            fcntl.ioctl(self.fd, what, b)
        except OSError as e:
            raise _plain(e, self.dev) from e
        return b

    def _start(self):
        w, h = self.size
        b = bytearray(208)
        struct.pack_into("I4xII4sI", b, 0, CAPTURE, w, h, self.fourcc.encode(), 1)
        self._call(_S_FMT, b)
        gw, gh, four = struct.unpack_from("II4s", b, 8)
        if (gw, gh, four.decode()) != (w, h, self.fourcc):
            raise CameraError(f"{self.dev} gives {gw} x {gh} {four.decode()}, not {w} x {h} {self.fourcc}")
        b = bytearray(204)
        struct.pack_into("IIIII", b, 0, CAPTURE, 0, 0, 1, self.fps)
        self._call(_S_PARM, b)
        n = struct.unpack_from("I", self._call(_REQ, bytearray(struct.pack("IIII4x", BUFFERS, CAPTURE, MMAP, 0))))[0]
        for i in range(n):
            q = self._call(_QUERY, self._buffer(i))
            at, long = struct.unpack_from("I", q, 64)[0], struct.unpack_from("I", q, 72)[0]
            self._maps.append(mmap.mmap(self.fd, long, offset=at))
            self._call(_QBUF, self._buffer(i))
        self._call(_ON, bytearray(struct.pack("i", CAPTURE)))
        self._running = True

    @staticmethod
    def _buffer(i: int = 0) -> bytearray:
        b = bytearray(88)
        struct.pack_into("II", b, 0, i, CAPTURE)
        struct.pack_into("I", b, 60, MMAP)
        return b

    def frame(self, wait: float = 1.0) -> Frame | None:
        """The next whole frame, or None if none came in ``wait`` seconds. A broken one is thrown away."""
        ready, _, bad = select.select([self.fd], [], [self.fd], wait)
        if not ready and not bad:
            return None
        try:
            b = self._call(_DQBUF, self._buffer())
        except CameraError as e:
            if isinstance(e.__cause__, OSError) and e.__cause__.errno == errno.EAGAIN:
                return None
            raise
        i, _, used, flags = struct.unpack_from("IIII", b, 0)
        sec, usec = struct.unpack_from("qq", b, 24)
        seq = struct.unpack_from("I", b, 56)[0]
        raw = self._maps[i][:used]
        self._call(_QBUF, self._buffer(i))
        whole = self.size[0] * self.size[1] * 2 if self.fourcc == "YUYV" else 1
        if flags & BROKEN or used < whole:
            return None
        return Frame(sec + usec * 1e-6, seq, raw, self.fourcc, self.size)

    # ---- the settings ------------------------------------------------------------------------------------------------
    def get(self, name: str) -> int:
        return struct.unpack("Ii", self._call(_G_CTRL, bytearray(struct.pack("Ii", CONTROLS[name], 0))))[1]

    def set(self, name: str, value: int):
        self._call(_S_CTRL, bytearray(struct.pack("Ii", CONTROLS[name], int(value))))

    def lock(self, light: dict) -> dict:
        """``light``: exposure (in 0.1 ms), gain, white_balance (in kelvin): held there. Returns what the camera now says."""
        self.set("exposure_auto", BY_HAND)
        self.set("white_balance_auto", 0)
        for k in ("exposure", "gain", "white_balance"):
            self.set(k, light[k])
        return {k: self.get(k) for k in ("exposure", "gain", "white_balance")}

    # ---- the end -----------------------------------------------------------------------------------------------------
    def close(self):
        fd, self.fd = getattr(self, "fd", -1), -1
        if fd < 0:
            return
        import fcntl

        try:
            if self._running:
                fcntl.ioctl(fd, _OFF, bytearray(struct.pack("i", CAPTURE)))
        except OSError:
            pass
        for m in self._maps:
            m.close()
        os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _plain(e: OSError, dev: str) -> CameraError:
    if e.errno == errno.EBUSY:
        return Busy(f"another program is using {dev}")
    if e.errno in (errno.ENODEV, errno.ENOENT, errno.ENXIO):
        return Gone(f"{dev} isn't there any more")
    if e.errno in (errno.EACCES, errno.EPERM):
        return CameraError(f"no permission to read {dev}")
    if e.errno == errno.ENOSPC:
        return CameraError(f"{dev}: no room left on its USB link")
    return CameraError(f"{dev}: {e.strerror or e}")

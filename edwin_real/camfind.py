"""Which cameras are plugged in, and whose they are.

A RealSense belongs to an arm's seat (1 to 4) by its serial number, the wide camera is ``table``: ``seats.py`` keeps both,
in the same private file as the arms. Finding them only reads; no camera is started.

A RealSense doesn't always give its serial number to Linux (not on a slow link, 29 Dec 2026), so RealSense's own tool is
asked (``rs-enumerate-devices``, 0.1 s; a camera that is filming doesn't notice). Without the tool, a camera is known by
its USB socket, and must stay in it.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass

from edwin_real import seats

REALSENSE = {"8086:0b3a": "RealSense D435i", "8086:0b07": "RealSense D435", "8086:0b5b": "RealSense D405",
             "8086:0ad3": "RealSense D415", "8086:0b5c": "RealSense D455"}
COLOUR = "03"                    # the USB part of a D435 or D435i that gives the colour picture
FAST = 5000                      # Mb/s
SYS = "/sys/class/video4linux"

_known: dict = {}                # {(socket, its number on the bus): serial}: the tool is asked only about a new camera


@dataclass
class Found:
    dev: str                     # /dev/video6: the one that gives the colour picture
    name: str
    socket: str                  # 1-6.1.2: where it's plugged in
    serial: str
    speed: int                   # Mb/s
    realsense: bool
    slow_part: str = ""          # on a slow link: "cable", "hub" (the hub's own cable or socket) or "pc"
    by_socket: bool = False

    @property
    def seat(self):
        return seats.seat_of("camera", self.serial)

    @property
    def hub(self) -> str:
        """The PC's own USB port its cable ends in, through whatever hubs: what's behind one port shares one link."""
        return self.socket.split(".")[0]

    @property
    def slow(self) -> bool:
        return self.realsense and self.speed < FAST

    def __str__(self):
        return f"{self.name} ({self.dev}, USB {self.socket})"


def crowded(those, found: list | None = None) -> list[list]:
    """The cameras of these seats that share one slow link, a list for each link: two of them on at once freeze each other."""
    out: dict = {}
    for f in find() if found is None else found:
        if f.slow and f.seat in those:
            out.setdefault(f.hub, []).append(f.seat)
    return [sorted(x) for x in out.values() if len(x) > 1]


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def find(sys: str = SYS, serials=None) -> list[Found]:
    """Every camera plugged in by USB. ``serials``: f() -> {socket: serial number} of the RealSense (default: the tool)."""
    seen: dict = {}
    for v in sorted(glob.glob(f"{sys}/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        part = os.path.realpath(f"{v}/device")
        d = part
        while len(d) > 5 and not os.path.exists(f"{d}/idVendor"):
            d = os.path.dirname(d)
        if len(d) > 5:
            seen.setdefault(d, []).append((v, _read(f"{part}/bInterfaceNumber"), _read(f"{v}/index")))
    asked, out = None, []
    for d, vs in seen.items():
        kind = f"{_read(f'{d}/idVendor')}:{_read(f'{d}/idProduct')}"
        rs = kind in REALSENSE
        first = [x for x in vs if x[2] in ("0", "")] or vs
        pick = next((x for x in first if x[1] == COLOUR), first[0]) if rs else first[0]
        socket = os.path.basename(d)
        serial, by_socket = _read(f"{d}/serial"), False
        if rs:
            key = (d, _read(f"{d}/devnum"))
            if key not in _known:
                asked = (serials or ask_realsense)() if asked is None else asked
                if socket in asked:
                    _known[key] = asked[socket]
            serial = _known.get(key, serial)
        if not serial:
            serial, by_socket = f"socket {socket}", True
        speed = _read(f"{d}/speed")
        f = Found("/dev/" + os.path.basename(pick[0]), REALSENSE.get(kind) or _read(f"{d}/product") or _read(f"{pick[0]}/name"),
                  socket, serial, int(float(speed)) if speed else 0, rs, by_socket=by_socket)
        if f.slow:
            f.slow_part = slow_part(d)
        out.append(f)
    return out


def ask_realsense() -> dict:
    """{socket: serial number} by RealSense's tool; empty without it."""
    try:
        r = subprocess.run(["rs-enumerate-devices"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return parse(r.stdout)


def parse(text: str) -> dict:
    out, serial = {}, ""
    for x in text.splitlines():
        k, _, v = x.partition(":")
        k, v = k.strip(), v.strip()
        if k == "Serial Number":
            serial = v
        elif k == "Physical Port" and serial:
            m = re.findall(r"/(\d+-[\d.]+)(?=/)", v)
            if m:
                out[m[-1]] = serial
    return out


def glass(serial: str, size: tuple = (1920, 1080), ask=None):
    """(``boardfind.Glass``, where it's from): the zoom and the lens's middle the factory wrote in this camera, by RealSense's tool, asked once and
    kept in ``lens.json`` in the home folder. Without the tool: the book's numbers, known less well."""
    from edwin_real import home_folder
    from edwin_real.boardfind import BOOK, Glass

    path, kept = os.path.join(home_folder(), "lens.json"), {}
    try:
        with open(path) as f:
            kept = json.load(f)
    except (OSError, ValueError):
        pass
    if serial not in kept:
        got = parse_lens((ask or _ask_lens)(), size).get(serial)
        if got is None:
            return BOOK, "the book's"
        kept[serial] = got
        os.makedirs(home_folder(), exist_ok=True)
        with open(path, "w") as f:
            json.dump(kept, f, indent=1)
    k = kept[serial]
    return Glass(k["fov_deg"], tuple(k["lens_px"]), 0.002, 1.0), "its own"


def _ask_lens() -> str:
    try:
        return subprocess.run(["rs-enumerate-devices", "-c"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def parse_lens(text: str, size: tuple = (1920, 1080)) -> dict:
    """{serial: {"fov_deg", "lens_px": from the picture's middle, at 1080 rows}} of each camera's colour pictures of that size."""
    out, serial, here, now = {}, "", False, {}
    for x in text.splitlines():
        m = re.search(r'Intrinsic of "([^"]+)"\s*/\s*(\d+)x(\d+)', x)
        if m:
            here, now = m[1] == "Color" and (int(m[2]), int(m[3])) == tuple(size), {}
            continue
        k, _, v = x.partition(":")
        k, v = k.strip(), v.strip()
        if k == "Serial Number":
            serial, here = v, False
        elif here and k in ("PPX", "PPY", "Fx", "Fy"):
            try:
                now[k] = float(v)
            except ValueError:
                here = False
            if len(now) == 4 and serial and 0.9 < now["Fy"] / (size[1] / 2 / math.tan(math.radians(21))) < 1.1:
                one = 1080 / size[1]
                out[serial] = {"fov_deg": round(2 * math.degrees(math.atan(size[1] / 2 / now["Fy"])), 4),
                               "lens_px": [round(one * (now["PPX"] - size[0] / 2), 2), round(one * (now["PPY"] - size[1] / 2), 2)]}
                here = False
    return out


def slow_part(d: str) -> str:
    """Where a slow link starts. Linux pairs each USB 2 port with its USB 3 half: if the hub's fast half is up, the hub is
    fine and the camera's cable isn't."""
    here = os.path.basename(d)
    if "." not in here:
        return "pc"
    hub, port = here.rsplit(".", 1)
    return "cable" if os.path.exists(f"{os.path.dirname(d)}/{hub}:1.0/{hub}-port{port}/peer") else "hub"


WHAT_TO_DO = {
    "cable": "the cable from the hub to this camera: push both ends in, turn the USB-C plug over; still slow: another cable, "
             "a USB 3 one (many USB-C cables aren't)",
    "hub": "the hub itself is slow: its own cable into a blue socket of the PC, pushed in; still slow: another cable, a USB 3 one",
    "pc": "into a blue socket of the PC, both ends pushed in, the USB-C plug turned over; still slow: another cable, a USB 3 one",
}

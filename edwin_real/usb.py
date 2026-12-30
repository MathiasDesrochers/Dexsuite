"""Several Gen3 lite on one PC by USB. Each one is a network plug of its own, and every one answers at the same address,
192.168.1.10, which can't be changed. So the address doesn't say which arm: the plug does.

``bind`` ties a socket (TCP or UDP) to one plug: what it sends goes out by that cable and no other. Linux allows that
without root since kernel 5.7. ``franka2/root_setup.sh`` names the plugs "arm<number>", gives each the PC's address, and
keeps the internet away from them. The number changes each time: which arm it is, its serial number says (``seats.py``).
"""

from __future__ import annotations

import itertools
import os
import socket
from dataclasses import dataclass

ARM_IP = "192.168.1.10"          # every Gen3 lite by USB
PC_IP = "192.168.1.11"           # the PC, on each plug (Kinova's guide, page 47)
DRIVER = "rndis_host"            # what Linux should run an arm's cable with
OTHER_DRIVERS = ("cdc_ether", "cdc_ncm", "cdc_eem", "cdc_subset", "cdc_mbim")      # or one of these: nobody writes which
MAKERS = ("0525", "1d6b")        # with those, root_setup.sh takes a plug for an arm only from these makers
_NET = "/sys/class/net"
_turn = itertools.count()


@dataclass
class Plug:
    name: str                    # Linux's name for it: arm12
    driver: str = ""
    addressed: bool = True       # it has PC_IP
    usb: str = ""                # its maker and model: 1234:5678

    @property
    def ours(self) -> bool:
        return is_arm_name(self.name)

    @property
    def like_an_arm(self) -> bool:
        """root_setup.sh takes it for an arm."""
        return self.ours or self.driver == DRIVER or (self.driver in OTHER_DRIVERS and self.usb[:4] in MAKERS)

    @property
    def maybe(self) -> bool:
        """It could be an arm that root_setup.sh doesn't know."""
        return not self.like_an_arm and self.driver in OTHER_DRIVERS


def is_arm_name(name: str) -> bool:
    return name.startswith("arm") and name[3:].isdigit()


def plugs() -> list[Plug]:
    """Every network plug on USB (not the Wi-Fi sticks), the arms among them."""
    if not hasattr(socket, "SO_BINDTODEVICE"):                          # Windows
        return []
    out = []
    for i, name in sorted(socket.if_nameindex()):
        drv = os.path.basename(os.path.realpath(f"{_NET}/{name}/device/driver")) if os.path.exists(
            f"{_NET}/{name}/device/driver") else ""
        usb = _usb_id(f"{_NET}/{name}/device") if drv else ""
        if is_arm_name(name) or (usb and not os.path.exists(f"{_NET}/{name}/phy80211")):
            out.append(Plug(name, drv, address(name) == PC_IP, usb))
    return out


def where(name: str) -> str:
    """The USB socket this plug is in: 1-1.3.1. An arm that restarts keeps it; the plug's name changes."""
    return os.path.basename(os.path.dirname(os.path.realpath(f"{_NET}/{name}/device")))


def plug_at(socket_: str) -> str | None:
    """The arm's plug in this USB socket now."""
    return next((p.name for p in plugs() if p.ours and where(p.name) == socket_), None)


def _usb_id(path: str) -> str:
    d = os.path.realpath(path)
    while len(d) > 5:
        if os.path.exists(f"{d}/idVendor"):
            return ":".join(open(f"{d}/{k}").read().strip() for k in ("idVendor", "idProduct"))
        d = os.path.dirname(d)
    return ""


def address(name: str) -> str:
    """The plug's own IPv4 address, or ''."""
    import fcntl
    import struct

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            return socket.inet_ntoa(fcntl.ioctl(s, 0x8915, struct.pack("256s", name.encode()[:15]))[20:24])
        except OSError:
            return ""


def bind(sock: socket.socket, plug: str | None):
    """Tie a socket to one plug, before it connects or sends. Its own port range per plug too: two arms' talks would
    else look the same to the firewall, which knows them by addresses and ports only."""
    if not plug:
        return
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, plug.encode() + b"\0")
    first = 20000 + 100 * (socket.if_nametoindex(plug) % 100)
    for _ in range(100):
        try:
            sock.bind(("", first + next(_turn) % 100))
            return
        except OSError as e:
            if e.errno != 98:                                          # taken: the next one
                raise
    raise OSError(f"no free port for {plug}")

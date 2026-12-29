"""``python -m edwin_real doctor``: what's there, and is it well? It reads. It never moves anything.

One line per thing. OK: fine. NO: what's wrong, and under it what to do. NEW: a robot without a seat yet. --: for
information.
"""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass

import numpy as np

from edwin_real import boards, guards, model, seats, usb
from edwin_real.driver import Arm, ArmError, LinkLost

GB = 1e9
DISK_FLOOR = 18                  # GB: franka2 must keep this free
ROOT_FILES = ("/etc/udev/rules.d/71-edwin-robots.rules", "/etc/udev/rules.d/86-edwin-not-braille.rules",
              "/etc/NetworkManager/system-connections/edwin-arms.nmconnection")
ROOT_LINE = "sudo ~/edwin-coord/root_setup.sh"
CAMERAS = {"8086:0b3a": "RealSense D435i", "8086:0b07": "RealSense D435", "8086:0b5b": "RealSense D405",
           "8086:0ad3": "RealSense D415", "8086:0b5c": "RealSense D455"}


@dataclass
class Line:
    mark: str                    # OK, NO, NEW, --
    what: str
    text: str
    do: str = ""

    def __str__(self):
        return f"{self.mark:<3} {self.what:<16} {self.text}" + (f"\n{'':<20} -> {self.do}" if self.do else "")


@dataclass
class Link:
    """How to reach one Gen3 lite."""

    ip: str
    port: int = 10000
    plug: str | None = None
    login: tuple | None = None


# ---- the PC ----------------------------------------------------------------------------------------------------------
def pc() -> list[Line]:
    out = [_code(), _disk()]
    if os.name != "posix":
        return out + [Line("--", "this PC", "isn't Linux: the USB checks are for franka2")]
    return out + [_root(), _internet(), _answers_back()]


def _code() -> Line:
    from importlib.metadata import version

    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(["git", "-C", here, "log", "-1", "--format=%h, %cd", "--date=format:%d %b %H:%M"], capture_output=True,
                       text=True)
    return Line("OK", "code", f"{r.stdout.strip() or 'no git here'}; Kinova's API {version('kortex_api')}")


def _disk() -> Line:
    free = shutil.disk_usage(os.path.expanduser("~")).free / GB
    if os.name == "posix" and free < DISK_FLOOR:
        return Line("NO", "disk", f"{free:.0f} GB free, less than {DISK_FLOOR}", "make room before anything is installed or filmed")
    return Line("OK", "disk", f"{free:.0f} GB free")


def _root() -> Line:
    missing = [f for f in ROOT_FILES if not os.path.exists(f)]
    if missing:
        return Line("NO", "USB permissions", "the root script hasn't run" if len(missing) == len(ROOT_FILES) else
                    f"the root script is half done: no {', '.join(missing)}", f"in a terminal here: {ROOT_LINE}")
    import grp

    try:
        mine = grp.getgrnam("plugdev").gr_gid in os.getgroups()
    except KeyError:
        mine = False
    if not mine:
        return Line("NO", "USB permissions", "this user isn't in the group plugdev", "log in as dexsuite")
    return Line("OK", "USB permissions", "the root script has run")


def _internet() -> Line:
    r = subprocess.run(["ip", "route", "get", "8.8.8.8"], capture_output=True, text=True)
    way = r.stdout.split(" dev ")[1].split()[0] if " dev " in r.stdout else ""
    # and the ways it could take later, if the Wi-Fi drops
    r = subprocess.run(["ip", "route", "show", "default"], capture_output=True, text=True)
    ways = [(x.split(" dev ")[1].split()[0], x) for x in r.stdout.splitlines() if " dev " in x]
    arms = {p.name for p in usb.plugs() if p.like_an_arm}
    lost = [w for w, x in [(way, ""), *ways] if w and (w in arms or f"via {usb.ARM_IP} " in f"{x} ")]
    if lost:
        return Line("NO", "internet", f"the PC takes an arm ({lost[0]}) for a way to the internet",
                    f"pull that arm's USB cable, run {ROOT_LINE}, plug it back")
    if not way:
        return Line("NO", "internet", "none", "look at the Wi-Fi, top right of the screen. The robots don't need it")
    try:
        socket.create_connection(("github.com", 443), timeout=4).close()
    except OSError as e:
        return Line("NO", "internet", f"by {way}, but github.com doesn't answer ({e})", "look at the Wi-Fi. The robots don't need it")
    return Line("OK", "internet", f"by {way}, not by an arm")


def _answers_back() -> Line:
    """Strict ``rp_filter`` would throw away the answers of all the arms but one."""
    bad = []
    for n in ["all", *(p.name for p in usb.plugs())]:
        with contextlib.suppress(OSError):
            with open(f"/proc/sys/net/ipv4/conf/{n}/rp_filter") as f:
                if f.read().strip() == "1":
                    bad.append(n)
    if bad:
        return Line("NO", "network filter", f"rp_filter is 1 for {', '.join(bad)}: the arms' answers would be dropped",
                    "tell the agent")
    return Line("OK", "network filter", "lets the arms' answers in")


# ---- the Gen3 lite ---------------------------------------------------------------------------------------------------
def gen3_all(links: list[Link] | None = None, login=None) -> list[Line]:
    out, seen = [], set()
    if links is None:
        links = []
        for p in usb.plugs():
            if p.maybe:
                out.append(Line("NO", "Gen3 lite?", f"a network plug I don't know ({p.name}, driver {p.driver}, USB {p.usb}). An "
                                "arm may show up like this", "if it's an arm: leave it in, and give the agent this line. If "
                                "it's somebody's network adapter: it's fine"))
            elif not p.like_an_arm:
                out.append(Line("--", "network adapter", f"{p.name} (driver {p.driver}, USB {p.usb}): not an arm, I think. If it "
                                "came with an arm's cable, tell the agent"))
            elif not p.ours:
                out.append(Line("NO", "Gen3 lite?", f"a plug that looks like an arm ({p.name}, USB {p.usb}) hasn't got its settings",
                                f"if the root script hasn't run: {ROOT_LINE}. Then pull its USB cable and plug it back. (A "
                                "phone sharing its internet looks the same: then it's fine)"))
            elif not p.addressed:
                out.append(Line("NO", "Gen3 lite", f"its plug ({p.name}) has no address yet",
                                "wait 10 s and run this again; still so: pull its USB cable and plug it back"))
            else:
                links.append(Link(usb.ARM_IP, plug=p.name, login=login))
    for k in links:
        line, serial = gen3(k)
        out.append(line)
        if serial in seen:
            out.append(Line("NO", "Gen3 lite", f"two arms say they are {serial}", "tell the agent"))
        seen.add(serial)
    return _by_seat(out) + _absent("gen3_lite", seen, bool(links) or any("Gen3" in x.what for x in out))


def gen3(k: Link) -> tuple[Line, str]:
    where = f"on {k.plug}" if k.plug else f"at {k.ip}:{k.port}"
    if not k.login:
        if _open(k):
            return Line("NO", "Gen3 lite", f"it answers {where}, but its login isn't here",
                        f"put it in {_login_file()}: the user on line 1, the password on line 2"), ""
        return _silent(where), ""
    arm = Arm(k.ip, k.login, guards.Guards(), go=False, port=k.port, plug=k.plug, say=lambda *_: None)
    try:
        with arm:
            s = arm.read()
            zone = arm.zone_left()
    except LinkLost as e:
        return (_silent(where) if "no arm answers" in str(e) else
                Line("NO", "Gen3 lite", f"{where}: it stopped answering ({e})", "check the cable, run this again")), arm.serial
    except ArmError as e:
        t = str(e)
        do = "is the login right? See the page, 'Before the arms'" if "CreateSession" in t else "leave it, and tell the agent"
        return Line("NO", "Gen3 lite", f"{where}: {t}", do), arm.serial
    seat = seats.seat_of("gen3_lite", arm.serial)
    what = f"Gen3 lite {seat or '?'}"
    text = (f"{arm.serial}, firmware {arm.firmware}, {s.volts:.0f} V, hottest motor {s.hottest:.0f} C, gripper "
            f"{1000 * model.width_for(s.grip):.0f} mm open\n{'':<20} joints {'  '.join(f'{x:.0f}' for x in s.q / model.DEG)} deg")
    if s.faults:
        return Line("NO", what, f"{text}\n{'':<20} IN FAULT: {', '.join(s.faults)}",
                    "don't clear it yet: look at the arm, tell the agent what you see"), arm.serial
    if not arm.known_firmware:
        return Line("NO", what, text, f"its firmware isn't 2.3: it can be read, the code won't move it. Tell the agent"), arm.serial
    if not s.still:
        return Line("NO", what, f"{text}\n{'':<20} it's MOVING", "is somebody driving it?"), arm.serial
    if zone:
        text += f"\n{'':<20} (our table limit for the pad is still on in it: 'zone off' takes it away)"
    if s.warnings:
        text += f"\n{'':<20} it warns: {', '.join(s.warnings)}"
    if seat is None:
        return Line("NEW", what, text, _seat_line("gen3_lite")), arm.serial
    return Line("OK", what, text), arm.serial


def gen3_serials(login) -> dict[str, str]:
    """{serial number: plug} of the arms that answer."""
    out = {}
    for p in usb.plugs():
        if p.ours and p.addressed:
            with contextlib.suppress(LinkLost):
                with Arm(usb.ARM_IP, login, guards.Guards(), plug=p.name, say=lambda *_: None) as arm:
                    out[arm.serial] = p.name
    return out


def take_seat(kind: str, serials: list[str], seat: int, name: str = "", replace: bool = False) -> str:
    """Seat the one robot plugged in that has none yet (or the only one plugged in). Returns what was done."""
    what = seats.KINDS[kind]
    if not serials:
        raise seats.SeatError(f"no {what} answers: run './edwin doctor'")
    new = [s for s in serials if seats.seat_of(kind, s) is None] or (serials if len(serials) == 1 else [])
    if len(new) != 1:
        raise seats.SeatError(f"{len(new) or 'none'} of the {what} plugged in "
                              + ("have no seat yet: which one do you mean? Leave one of them plugged in" if new else
                                 "needs a seat. To move one, leave only that one plugged in"))
    seats.give(kind, new[0], seat, name, replace)
    return f"{what} {new[0]} has seat {seat}. Put a sticker with a {seat} on it."


def _open(k: Link) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(3)
        try:
            usb.bind(s, k.plug)
            s.connect((k.ip, k.port))
            return True
        except OSError:
            return False


def _silent(where) -> Line:
    return Line("NO", "Gen3 lite", f"its cable is in ({where}), but it doesn't answer",
                "wait until its light is green (30 s), run this again; still so: pull its USB cable and plug it back")


def _login_file() -> str:
    from edwin_real import home_folder

    return os.path.join(home_folder(), "login.txt")


def _seat_line(kind) -> str:
    f = seats.free(kind)
    flag = "" if kind == "gen3_lite" else " --so101"
    return f"give it its seat: ./edwin seat {f[0] if f else 'N --replace'}{flag}" + (
        "   (or another free one: " + ", ".join(map(str, f[1:])) + ")" if len(f) > 1 else "")


def _by_seat(lines):
    return sorted(lines, key=lambda x: (x.what[-1] not in "1234", x.what))


def _absent(kind, seen, any_) -> list[Line]:
    name, d = seats.KINDS[kind], seats.load()[kind]
    out = [Line("--", f"{name} {s}", "not plugged in, or not on") for s, x in sorted(d.items()) if x["serial"] not in seen]
    if not any_ and not out:
        out = [Line("--", name, "none plugged in")]
    return out


# ---- the SO-101 ------------------------------------------------------------------------------------------------------
def so101_all(found: list | None = None) -> list[Line]:
    if os.name != "posix":
        return []
    found = boards.find() if found is None else found
    lines = [so101(b) for b in found]
    return _by_seat(lines) + _absent("so101", {b.serial for b in found}, bool(found))


def so101(b) -> Line:
    seat = seats.seat_of("so101", b.serial)
    what = f"SO-101 {seat or '?'}"
    text = f"board {b.serial} ({b.dev})"
    try:
        ms = boards.look(b.dev)
    except PermissionError:
        return Line("NO", what, f"{text}: no permission to read it", f"{ROOT_LINE}, then pull its USB cable and plug it back")
    except OSError as e:
        return Line("NO", what, f"{text}: can't be opened ({e.strerror or e})", "pull its USB cable and plug it back")
    if not ms:
        return Line("NO", what, f"{text}: no motor answers", "is its own power supply plugged in and on?")
    v = min(m.volts for m in ms)
    kind = next((n for lo, hi, n in boards.VOLTS if lo <= v <= hi), None)
    text += f", {len(ms)} motors of 6, {v:.1f} V{f' ({kind} arm)' if kind else ''}, hottest {max(m.celsius for m in ms)} C"
    gone = [i for i in boards.MOTORS if i not in {m.id for m in ms}]
    if gone:
        return Line("NO", what, text, f"motor {', '.join(map(str, gone))} (1 is the base, 6 the gripper) doesn't answer: push in "
                    f"the small cable that goes to it. All the ones after it too? The cable just before the first of them")
    if kind is None:
        return Line("NO", what, text, "that voltage is for neither kind of arm (7.4 or 12 V): check its power supply before going on")
    if max(m.celsius for m in ms) > boards.HOT:
        return Line("NO", what, text, "too hot: switch it off, holding it, and let it cool")
    err = [m.id for m in ms if m.error]
    if err:
        return Line("NO", what, text, f"motor {', '.join(map(str, err))} says it has an error: tell the agent")
    if seat is None:
        return Line("NEW", what, text, _seat_line("so101"))
    return Line("OK", what, text + (". No serial number: it's known by its USB socket, keep it in the same one" if b.by_socket else ""))


# ---- the cameras -----------------------------------------------------------------------------------------------------
def cameras(sys: str = "/sys/class/video4linux") -> list[Line]:
    if os.name != "posix":
        return []
    seen = {}
    for v in sorted(glob.glob(f"{sys}/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        d = os.path.realpath(f"{v}/device")
        while len(d) > 5 and not os.path.exists(f"{d}/idVendor"):
            d = os.path.dirname(d)
        seen.setdefault(d, []).append(v)
    out = []
    for d, vs in seen.items():
        def read(k):
            return open(f"{d}/{k}").read().strip() if os.path.exists(f"{d}/{k}") else ""

        with open(f"{vs[0]}/name") as f:
            name = f.read().strip()
        i = f"{read('idVendor')}:{read('idProduct')}"
        dev, speed = "/dev/" + os.path.basename(vs[0]), read("speed")
        text = f"{CAMERAS.get(i, name)}{' ' + read('serial') if i in CAMERAS and read('serial') else ''} ({dev})"
        if not os.access(dev, os.R_OK | os.W_OK):
            out.append(Line("NO", "camera", f"{text}: no permission to read it", f"{ROOT_LINE}, then plug it again"))
        elif i in CAMERAS and speed.isdigit() and int(speed) < 5000:
            out.append(Line("NO", "camera", f"{text}: on a slow USB link ({speed} Mb/s)",
                            "a blue USB 3 plug of the PC itself, with the camera's own USB 3 cable, not the arms' hub"))
        else:
            out.append(Line("OK", "camera", text))
    return out or [Line("--", "camera", "none plugged in")]


# ---- all of it -------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def pretend(n: int = 4):
    """(links, boards): ``n`` pretend arms of each kind, all well."""
    from edwin_real.standin import StandIn

    with contextlib.ExitStack() as st:
        arms = [st.enter_context(StandIn(serial=f"PRETEND-{k + 1}")) for k in range(n)]
        bs = [st.enter_context(boards.PretendBoard(f"PRETEND-B{k + 1}")) for k in range(n)] if os.name == "posix" else []
        yield [Link(a.ip, a.port, login=("a", "b")) for a in arms], bs


def look(login=None, links=None, found=None) -> list[Line]:
    return pc() + gen3_all(links, login) + so101_all(found) + cameras()


def show(lines: list[Line], say=print) -> int:
    for x in lines:
        say(str(x))
    bad, new = sum(x.mark == "NO" for x in lines), sum(x.mark == "NEW" for x in lines)
    there = sum(x.mark in ("OK", "NEW") and x.what.startswith(("Gen3", "SO-101")) for x in lines)
    say("")
    say(f"{there} robot{'s' * (there != 1)} answering"
        + (f", {new} without a seat yet" if new else "")
        + (f". {bad} thing{'s' * (bad != 1)} to fix: the lines with NO." if bad else ". Nothing to fix.") + " Nothing moved.")
    return 1 if bad else 0

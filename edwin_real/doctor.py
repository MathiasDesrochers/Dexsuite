"""``python -m edwin_real doctor``: what's there, and is it well? It reads. It never moves anything.

One line per thing. OK: fine. NO: what's wrong, and under it what to do. NEW: a robot without a seat yet. --: for
information.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
from dataclasses import dataclass

import numpy as np

from edwin_real import boards, camfind, guards, model, seats, usb
from edwin_real.driver import Arm, ArmError, LinkLost

GB = 1e9
DISK_FLOOR = 18                  # GB: franka2 must keep this free
ROOT_FILES = ("/etc/udev/rules.d/71-edwin-robots.rules", "/etc/udev/rules.d/86-edwin-not-braille.rules",
              "/etc/NetworkManager/system-connections/edwin-arms.nmconnection")
ROOT_LINE = "sudo ~/edwin-coord/root_setup.sh"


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
        return Line("NO", what, text, "its firmware is neither 2.1 nor 2.3: it can be read, the code won't move it. Tell the agent"), arm.serial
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


def sockets() -> dict[str, str]:
    """{an arm's serial number: the USB socket it was plugged in when it was last found}."""
    from edwin_real import home_folder

    with contextlib.suppress(OSError, ValueError):
        with open(os.path.join(home_folder(), "sockets.json")) as f:
            return json.load(f)
    return {}


def gen3_plug(login, serial: str) -> str | None:
    """The plug of this one arm. It looks first at the USB socket where it was last, so the others are left alone: one may
    be in the middle of its firmware update, or moving."""
    from edwin_real import home_folder

    kept = os.path.join(home_folder(), "sockets.json")
    last = sockets()
    for p in sorted((p for p in usb.plugs() if p.ours and p.addressed), key=lambda p: usb.where(p.name) != last.get(serial)):
        with contextlib.suppress(LinkLost):
            with Arm(usb.ARM_IP, login, guards.Guards(), plug=p.name, say=lambda *_: None) as arm:
                here = arm.serial
            if last.get(here) != usb.where(p.name):
                last[here] = usb.where(p.name)
                with open(kept, "w") as f:
                    json.dump(last, f)
            if here == serial:
                return p.name
    return None


def take_seat(kind: str, serials: list[str], seat: int, name: str = "", replace: bool = False) -> str:
    """Seat the one robot plugged in that has none yet (or the only one plugged in). Returns what was done."""
    what = seats.KINDS[kind]
    if not serials:
        raise seats.SeatError(f"no {what} answers: run './edwin doctor'")
    new = serials if len(serials) == 1 else [s for s in serials if seats.seat_of(kind, s) is None]
    if len(new) != 1:
        raise seats.SeatError(f"{len(new) or 'none'} of the {what} plugged in "
                              + ("have no seat yet: which one do you mean? " if new else "needs a seat. To move one: ")
                              + ("'./edwin look all' shows them; then add --which and the end of its serial number"
                                 if kind == "camera" else "leave only that one plugged in"))
    seats.give(kind, new[0], seat, name, replace)
    return f"{what} {new[0]} has seat {seat}. Put a sticker with {'a ' if seat != seats.TABLE else ''}{seat} on it."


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
def cameras(sys: str = camfind.SYS, serials=None, running=None, trial=None) -> list[Line]:
    """Each one: whose it is, its link, and does it give a picture? ``running``: what the cameras' own program says, if
    it's on (default: ask it). ``trial``: f(camera) -> what's wrong, or "" (default: open it and take one picture)."""
    if os.name != "posix":
        return []
    found = camfind.find(sys, serials)
    if running is None:
        from edwin_real.cameras import Remote

        running = Remote().alive() or {}
    out = [_camera(f, found, running.get("cameras", {}), trial or _picture) for f in found]
    out.sort(key=lambda x: (x.what[-1] not in "1234", x.what[-1] == "?", x.what))
    return out + _absent("camera", {f.serial for f in found}, bool(found))


def _camera(f, found: list, running: dict, trial) -> Line:
    seat = f.seat
    what = "camera" if seat is None else f"camera {seat}"
    text = f"{f.name} {f.serial} ({f.dev}, USB {f.socket})"
    if not os.access(f.dev, os.R_OK | os.W_OK):
        return Line("NO", what, f"{text}: no permission to read it", f"{ROOT_LINE}, then pull its USB cable and plug it back")
    if seat is not None and sum(x.seat == seat for x in found) > 1:
        return Line("NO", what, f"{text}: two cameras have this seat (the same serial number, or none)", "leave only the right one in")
    wrong = _filming(running[str(seat)]) if str(seat) in running else trial(f)
    if wrong:
        return Line("NO", what, f"{text}: {wrong}", "close that program, run this again" if wrong == BUSY else
                    camfind.WHAT_TO_DO[f.slow_part] if f.slow else "pull its USB cable, plug it back, run this again")
    if f.slow:
        other = [x for x in found if x is not f and x.slow and x.hub == f.hub]
        text += f": gives a picture, on a slow USB link ({f.speed} Mb/s)" + (
            f"\n{'':<20} {' and '.join(x.serial for x in other)} too, on the same hub: they can't film together" if other else "")
        return Line("NO", what, text, camfind.WHAT_TO_DO[f.slow_part] + ("" if seat else f"\n{'':<20} -> {_camera_seat(f)}"))
    if seat is None:
        kind = seats.free("camera")
        if not (set(kind) - {seats.TABLE} if f.realsense else seats.TABLE in kind):
            return Line("--", what, f"{text}: gives a picture. It has no seat, and none is free: not ours?")
        return Line("NEW", what, f"{text}: gives a picture", _camera_seat(f))
    return Line("OK", what, text + (". No serial number: it's known by its USB socket, keep it in the same one" if f.by_socket else ""))


BUSY = "another program is using it"


def _picture(f) -> str:
    from edwin_real import camlook
    from edwin_real.webcam import Busy, CameraError

    try:
        return "" if camlook.first(f) is not None else f"it's there, but gives no picture ({camlook.FIRST:.0f} s)"
    except Busy:
        return BUSY
    except CameraError as e:
        return str(e)


def _filming(x: dict) -> str:
    """What the cameras' own program says of one."""
    if x["state"] == "on" and x["last_s"] is not None and x["last_s"] < 1.0:
        return ""
    return f"the cameras' program gets nothing from it ({x['state']})"


def _camera_seat(f) -> str:
    free = [s for s in seats.free("camera") if (s == seats.TABLE) != f.realsense]
    n = "N --replace" if not free else free[0]
    return (f"give it its seat: ./edwin seat {n} --camera --which {f.serial.split()[-1][-4:]}"
            + ("   (the number of the arm it's on)" if f.realsense else ""))


def camera_serials(seat, which: str = "", found=None) -> list[str]:
    """The cameras ``seat --camera`` may mean: for an arm the RealSense, for the table the others. ``which``: the end of a
    serial number, or a USB socket."""
    found = camfind.find() if found is None else found
    if which:
        got = [f.serial for f in found if f.serial.endswith(which) or f.socket == which]
        if len(got) != 1:
            raise seats.SeatError(f"{len(got) or 'no'} camera{'s' * (len(got) > 1)} plugged in with {which} at the end: "
                                  "run './edwin look all'")
        return got
    return [f.serial for f in found if f.realsense != (seat == seats.TABLE)]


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
    cams = sum(x.what.startswith("camera") and x.text != "none plugged in" and "not plugged in" not in x.text for x in lines)
    say(f"{there} robot{'s' * (there != 1)} answering"
        + (f", {cams} camera{'s' * (cams != 1)}" if cams else "")
        + (f", {new} without a seat yet" if new else "")
        + (f". {bad} thing{'s' * (bad != 1)} to fix: the lines with NO." if bad else ". Nothing to fix.") + " Nothing moved.")
    return 1 if bad else 0

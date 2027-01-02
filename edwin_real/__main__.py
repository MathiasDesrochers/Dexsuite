"""The commands for one real Gen3 lite.

    python -m edwin_real read                          # on a stand-in arm: nothing real
    python -m edwin_real doctor                        # everything plugged into this PC, reading only
    python -m edwin_real --seat 1 read                 # the real arm of seat 1, reading only
    python -m edwin_real --seat 1 --go home            # the real one, moving

On franka2, ``~/edwin-coord/edwin`` stands for ``python -m edwin_real``. On a PC with one arm, ``--ip 192.168.1.10`` does
without seats.

Without ``--go`` a command checks everything and says what it would do; it sends nothing that moves the arm.
Ctrl+C stops the arm. In a Windows terminal, a click in the window selects text and the first Ctrl+C then only copies:
press it again. From another terminal: ``stop``, every arm that answers. The Xbox pad's RB button stops the arm without this PC.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import numpy as np

from edwin_real import guards, halt, home_folder, model, move, sheet, way
from edwin_real import place as pl
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.paths import BadPath
from edwin_real.seats import SeatError
from edwin_real.touch import hand_over
from edwin_real.webcam import CameraError

DEG = model.DEG


def login() -> tuple[str, str]:
    """The arm's user and password: never in the repo, never printed. From ``EDWIN_ARM_LOGIN`` (user:password), else
    ``login.txt`` in the home folder (two lines), else asked."""
    v = os.environ.get("EDWIN_ARM_LOGIN")
    if v and ":" in v:
        return tuple(v.split(":", 1))
    path = os.path.join(home_folder(), "login.txt")
    if os.path.exists(path):
        with open(path) as f:
            a = [x.strip() for x in f.read().splitlines() if x.strip()]
        if len(a) == 2:
            return a[0], a[1]
        raise SystemExit(f"{path} must have two lines: the user, then the password")
    if not sys.stdin.isatty():
        raise SystemExit(f"no login for the arm: put the user and the password on two lines in {path}")
    import getpass

    return input("the arm's user: "), getpass.getpass("its password: ")


def kept_login() -> tuple[str, str] | None:
    """The login if it's kept somewhere, without asking."""
    if os.environ.get("EDWIN_ARM_LOGIN") or os.path.exists(os.path.join(home_folder(), "login.txt")):
        return login()
    return None


def a_seat(x: str):
    if x in ("1", "2", "3", "4"):
        return int(x)
    if x == "table":
        return x
    raise argparse.ArgumentTypeError(f"{x}: 1, 2, 3, 4 or table")


def parser():
    p = argparse.ArgumentParser(prog="python -m edwin_real", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", help="the real arm's address (by USB: 192.168.1.10). Without it: a stand-in arm")
    p.add_argument("--seat", type=int, choices=(1, 2, 3, 4), help="the real arm of this seat, found by its serial number "
                   "(Linux); it's also that arm of the table")
    p.add_argument("--go", action="store_true", help="really move. Without it nothing is sent")
    p.add_argument("--speed", type=float, default=1.0, help="1 (default): 10 deg/s and 50 mm/s at most; up to 4")
    p.add_argument("--camera", action="store_true", help="the camera and its collar are on the hand")
    p.add_argument("--alone", action="store_true", help="with --seat: don't look at the other arms. Only if somebody saw that "
                   "none of them is within this one's reach")
    p.add_argument("--arm", type=int, default=4, choices=(1, 2, 3, 4), help="without --seat: which arm of the table the stand-in is (default 4)")
    p.add_argument("--base-height", type=float, metavar="MM", help="the base's underside over the table, by a ruler: used "
                   "until the marks are done (default: about 45)")
    p.add_argument("--place", help="the arm's place, as 'mark 4' saved it (default: place.json in the home folder)")
    s = p.add_subparsers(dest="what", required=True, metavar="command")

    def cmd(name, text):
        return s.add_parser(name, help=text, description=text)

    c = cmd("doctor", "what's plugged in, which one is which, and is it well? Reads, never moves")
    c.add_argument("--pretend", action="store_true", help="on 4 pretend Gen3 lite")
    c = cmd("seat", "give the robot just plugged in its seat, 1 to 4: kept by its serial number. With --camera: a camera's")
    c.add_argument("number", type=a_seat, metavar="1-4 (or table, for the wide camera)")
    c.add_argument("--camera", dest="cam", action="store_true", help="the camera of this arm, or of the table")
    c.add_argument("--which", default="", help="with --camera, several being plugged in: the end of its serial number, or its USB socket")
    c.add_argument("--name", default="")
    c.add_argument("--replace", action="store_true", help="even if another robot had this seat")
    cmd("pages", "each arm's own web page at its own address (http://localhost:8003 for arm 3), until Ctrl+C")
    c = cmd("look", "one picture of a seat's camera, kept as a file; 'all': every camera plugged in, each with its number on it")
    c.add_argument("number", type=lambda x: x if x == "all" else a_seat(x), metavar="1-4, table or all")
    c.add_argument("--pretend", action="store_true", help="on a pretend camera")
    c.add_argument("--from", dest="address", metavar="http://...", help="ask the cameras' program at this address")
    c = cmd("cameras", "keep the table's cameras on (those that have a seat) and answer whoever asks for a picture (games, other PCs), until Ctrl+C")
    c.add_argument("--one", action="store_true", help="only one camera on at a time: slower, for when they can't run together")
    c.add_argument("--film", metavar="FOLDER", help="film them all into this folder")
    c.add_argument("--test", type=float, metavar="MINUTES", help="film them all for so long, count what's missing, end")
    c.add_argument("--pretend", action="store_true", help="pretend cameras")
    c.add_argument("--port", type=int, default=8791)
    cmd("match", "which camera is on which arm: the arms open their fingers one after the other, and each camera that sees its "
                 "own gets that arm's seat. Needs --go")
    c = cmd("light", "find one exposure and white balance for the four arms' cameras, and hold it. They must see the table")
    c = cmd("pose", "'home', slowly, for somebody to watch the camera's cable, and a picture from there")
    c.add_argument("--cable-ok", action="store_true", help="don't move: note that somebody saw it go there and the cable was fine")
    c = cmd("arm1", "the arm that only looks, its power off: its live picture, the outline the board must fill, which way to turn what; kept once it fits. "
                    "Then no other arm moves if it isn't there any more. 'arm1 off': stop watching it. 'arm1 left': somebody put it back as it was left")
    c.add_argument("do", nargs="?", choices=("place", "off", "left"), default="place")
    c.add_argument("--stand", action="store_true", help="the camera is on a stand on arm 1's side, not on its hand: arm 1 stays where it was left")
    c.add_argument("--once", action="store_true", help="end as soon as it's kept")
    c.add_argument("--port", type=int, default=8792, help="of the page with its picture")
    c.add_argument("--pretend", action="store_true", help="on a pretend camera; nothing is kept")
    c = cmd("read", "where the arm is, its gripper, its faults")
    c.add_argument("--every", type=float, help="again every so many seconds, until Ctrl+C")
    c = cmd("joint", "turn one joint by a few degrees")
    c.add_argument("number", type=int)
    c.add_argument("degrees", type=float)
    c.add_argument("--stop-after", type=float, metavar="S", help="stop on purpose after S seconds: how far does it go on?")
    c.add_argument("--quick", action="store_true", help="with --stop-after: the emergency stop instead of the normal one")
    c = cmd("joints", "go to a joint pose, straight there: six angles in degrees, x for a joint that stays as it is")
    c.add_argument("angles", nargs=6, type=lambda x: None if x == "x" else float(x), metavar="DEG")
    c = cmd("home", "go where the arm waits, its fingers open: over the board, where its camera sees all of it")
    c.add_argument("--kinova", action="store_true", help="Kinova's own Home instead. Only for an arm alone")
    cmd("aside", "go behind its base, its fingers closed: room over the table for somebody's hands. Its base must be clamped: the weight hangs behind it")
    c = cmd("retract", "fold up, the pose to switch it off from: it has no brakes. With --camera the hand doesn't turn round; else Kinova's Retract")
    c.add_argument("--kinova", action="store_true", help="Kinova's own Retract with the camera on too: the camera and its cable go round")
    cmd("holder", "the hand level, the side its camera goes on facing up, where the other arms are farthest: to put the "
                  "camera's holder on or take it off")
    c = cmd("grip", "the gripper: open, close, or a width in mm")
    c.add_argument("to")
    cmd("stop", "from another terminal: stop every arm that answers, or the one of --seat. The programs that move one end, and move nothing more")
    cmd("clear", "clear a fault, after looking at why")
    c = cmd("zone", "the arm's own table zone, for when somebody drives it with the pad: on, or off. It stays until 'off'")
    c.add_argument("state", choices=("on", "off"))
    c.add_argument("--height", type=float, default=25.0,
                   help="mm: how low the gripper's centre may go; the closed fingertips are 28 mm lower (default 25)")
    c = cmd("over", "the hand straight down over the sheet's middle, fingers closed: ready for the marks")
    c.add_argument("--height", type=float, default=120.0, help="mm between the fingertips and the table (default 120)")
    c = cmd("mark", "the closed fingertips are on this point of the sheet: read where that is. The first one starts again; the last one gives the place")
    c.add_argument("number", type=int, choices=tuple(sheet.POINTS))
    c = cmd("touch", "this arm's four points without the pad: it goes over each one, the keyboard's arrows bring its fingertips onto it. Gives its place, and "
                 "goes back to where it waits. On the bare sheet, before the grid lies on it, the other arms where they wait (home)")
    c.add_argument("--corners", action="store_true", help="the grid and the cubes stay: only the two marks beside the grid. The cameras must have seen where they are")
    c = cmd("hover", "the closed fingertips over a point of the sheet or a pocket: is the place right?")
    c.add_argument("over", help="1 to 8, or a pocket: C3, 4-1")
    c.add_argument("--height", type=float, default=60.0, help="mm between the fingertips and the table (default 60)")
    c = cmd("cube", "the first real cube: from one pocket of the test piece to the other and back, its picture taken after each drop. The piece lies in its "
                    "outline on the sheet, an orange or blue cube in B3, nothing else on the table")
    c.add_argument("--times", type=int, default=1, help="how many times there and back (default 1)")
    c.add_argument("--empty", action="store_true", help="all of it without a cube")
    c.add_argument("--from", dest="at", default="B3", help="the pocket the cube is in (default B3)")
    c = cmd("play", "play games: connect5 or meeting. On pretend arms and cameras, unless --go")
    c.add_argument("game", choices=("connect5", "meeting"))
    c.add_argument("--go", action="store_true", default=argparse.SUPPRESS, help="the real arms 2, 3 and 4, arm 1's camera placed first ('arm1')")
    c.add_argument("--speed", type=float, default=argparse.SUPPRESS, help="1, slow, to 4 (default here: 3)")
    c.add_argument("--no-pictures", dest="pictures", action="store_false", help="nobody looks and arm 1's camera isn't needed: the players read where the cubes "
                   "are, and somebody vouches that the 20 are home")
    c.add_argument("--trust", action="store_true", help="when a picture shows a cube elsewhere than the game has it: say so and go on, instead of stopping")
    c.add_argument("--out", default="", help="the folder for the games (default: runs/ in the home folder)")
    c.add_argument("--pretend-seed", type=int, default=0, help="without --go: where the pretend arms truly stand")
    settings_parser(c, without=("game", "table", "arm1", "jobs"))
    from edwin_real import turn

    turn.arguments(cmd("turn", "one turn, step by step: an arm's photo, an LLM's answer, the move after your Enter, a photo after. 'turn photo 4': nothing moves. "
                               "'turn ask 4 --model NAME': nothing moves. 'turn 4 --model NAME --go': arm 4 moves. With the arms and the cubes that are there"), settings_parser)
    from edwin_real import reset

    reset.arguments(cmd("reset", "every cube back in its own pocket, from what the cameras see now: also after a crash, or when somebody moved the cubes. Without --go it only "
                                 "says what it would do. An arm that was stopped in the middle of a move is brought back first"))
    c = cmd("llm", "a free LLM that reads pictures, on this computer's own card: starts it. 'llm stop' ends it. Then: turn ask 4 --model qwen")
    c.add_argument("do", nargs="?", choices=("start", "stop"), default="start")
    c = cmd("paper", "how large the printed sheet came out: what a real ruler says of its 100 mm ruler. Without a number: what's kept")
    c.add_argument("ruler", nargs="?", type=float, help="mm")
    from edwin_real import show

    show.arguments(cmd("show", "the cubes that are there go onto the board and back, without an LLM, filmed by the table's camera: for a video. On pretend arms, unless --go"))
    c = cmd("screen", "the page to watch beside the table: it follows the newest turn or game, until Ctrl+C")
    c.add_argument("folder", nargs="?", default="", help="a run's folder (default: the newest one of the home folder)")
    c.add_argument("--port", type=int, default=8060)
    return p


def settings_parser(c, without=()):
    """The games' own choices (``python -m fourarms play --help``), but for what this table decides itself."""
    from dataclasses import fields

    from fourarms.__main__ import settings_parser as theirs
    from fourarms.settings import Settings

    one = argparse.ArgumentParser(add_help=False)
    theirs(one)
    for x in one._actions:
        if x.dest not in without:
            c._add_action(x)
    c.set_defaults(**{f.name: f.default for f in fields(Settings) if f.name in without and f.name != "game"})


MOVES = {"joint", "joints", "home", "aside", "retract", "holder", "grip", "over", "touch", "hover", "cube", "pose"}      # these look at the other arms


@contextlib.contextmanager
def connected(a, say=print):
    """The arm these commands talk to: the real one with ``--ip``, else a stand-in that starts where it was left."""
    logs = os.path.join(home_folder(), "logs")
    os.makedirs(logs, exist_ok=True)
    log = os.path.join(logs, time.strftime("%Y%m%d-%H%M%S-") + a.what + ("" if a.ip or a.seat else "-standin") + ".jsonl")
    g = guards.make(camera=a.camera or a.what == "holder")
    kw = dict(go=a.go, log=log, say=say, undo_dir=os.path.join(home_folder(), "undo"))
    if a.ip or a.seat:
        word = login()
        if a.seat:
            from edwin_real import doctor, seats, usb

            want = seats.serial_at("gen3_lite", a.seat)
            if want is None:
                raise ArmError(f"no arm has seat {a.seat} yet: plug it in, then './edwin seat {a.seat}'")
            plug = doctor.gen3_plug(word, want)
            if plug is None:
                raise ArmError(f"the arm of seat {a.seat} doesn't answer: run './edwin doctor'")
            kw.update(plug=plug, expect=want)
            if a.what in MOVES and not a.alone:
                from edwin_real import others

                g.others = others.around(word, a.seat, g.camera)
                if a.go:
                    from edwin_real import eye

                    eye.before_moving(say)
        with Arm(a.ip or usb.ARM_IP, word, g, **kw) as arm:
            try:
                yield arm
            finally:
                if a.seat and arm.link:
                    with contextlib.suppress(ArmError):
                        from edwin_real import others

                        others.saw(arm.serial, arm.read())
        return
    from edwin_real.standin import StandIn

    say("(a stand-in arm: nothing real. --ip for the real one)")
    kept = os.path.join(home_folder(), "standin.npz")
    q, grip = model.RETRACT, 0.0
    if os.path.exists(kept):
        with np.load(kept) as z:
            q, grip = z["q"], float(z["grip"])
    kw["undo_dir"] = None
    at = pl.kept(a.arm, a.place or pl.default_path()) or pl.nominal(a.arm)
    with StandIn(q=q, rate=4) as s:
        s.grip = s._grip_to = grip
        if a.what in ("touch", "mark"):
            s.table = -pl.nominal(a.arm).pos[2] if s.table is None else s.table          # something to touch
        if a.what == "cube" and not a.empty:
            from edwin_real import pretend

            pretend.Cubes({"the cube": a.at}, {a.arm: at}).join(a.arm, s)
        with Arm(s.ip, ("standin", "standin"), g, port=s.port, **kw) as arm:
            yield arm
        np.savez(kept, q=s.q * DEG, grip=s.grip)


def the_place(a, needed: bool) -> pl.Place:
    path = a.place or pl.default_path()
    if os.path.exists(path):
        p = pl.Place.load(path)
        if p.arm != a.arm:
            raise SystemExit(f"{path} is arm {p.arm}'s place, not arm {a.arm}'s")
        if pl.kept(a.arm, path):
            print(f"{p} (marks of {p.when})")
            return p
        print(f"(the marks of {p.when} don't count any more: table.json says arm {a.arm} stands somewhere else)")
    if needed:
        raise Refused(f"where the arm stands isn't known: do 'touch' first, or 'mark' with the pad on its points {', '.join(map(str, pl.points(a.arm)))}")
    return pl.nominal(a.arm, None if a.base_height is None else a.base_height / 1000)


def do_mark(arm, a):
    """One mark at a time, kept in a file between two commands."""
    import json

    ks = pl.points(a.arm)
    if a.number not in ks:
        raise Refused(f"arm {a.arm} doesn't touch {sheet.called(a.number)}: its points are {', '.join(map(str, ks))}")
    k, kept = a.number, os.path.join(home_folder(), "marks.json")
    got = {}
    if k != ks[0] and os.path.exists(kept):
        with open(kept) as f:
            d = json.load(f)
        if time.time() - d["t"] < 3600 and d["arm"] == arm.serial:
            got = {int(i): np.array(v) for i, v in d["tips"].items()}
    got[k] = pl.touch(arm)
    arm.log("mark", mark=k, tip=got[k])
    with open(kept, "w") as f:
        json.dump({"t": time.time(), "arm": arm.serial, "tips": {i: v.tolist() for i, v in got.items()}}, f)
    x, y, z = 1000 * got[k]
    print(f"mark {k} read: x {x:.1f}, y {y:.1f}, z {z:.1f} mm from the base")
    left = [i for i in ks if i not in got]
    if left:
        print(f"lift the hand, then mark {left[0]}")
        return
    p = pl.solve(a.arm, got)
    path = a.place or pl.default_path()
    p.save(path)
    print(f"{p}\nthe check mark was {1000 * p.check:.1f} mm off (4 allowed), the base leans {p.lean / DEG:.1f} deg. "
          f"Kept in {path}\nNow lift the hand with the pad.")


def do_touch(arm, a) -> int:
    """From where it waits to its four points, and back there. The two others may wait where they wait."""
    from edwin_real import touch

    from fourarms.board import HOME

    if a.corners and not set(pl.corners(a.arm)) <= set(pl.marks_seen()):
        raise Refused("nobody has kept where the cameras see the corner marks: without --corners, on the bare sheet")
    arm._need_go("touching the marks")
    with touch.Keyboard() as keys:
        move.to_wait_shut(arm, a.arm, a.speed)
        t = touch.Touch(arm, pl.nominal(a.arm, None if a.base_height is None else a.base_height / 1000), speed=a.speed,
                        cubes=dict(HOME) if a.corners else None)
        p = touch.drive(t, keys, a.place or pl.default_path())
        move.go_home(arm, a.arm, a.speed)
    return 0 if p else 1


def look_around(a) -> int:
    from edwin_real import doctor, seats

    if a.what == "seat" and a.cam:
        print(doctor.take_seat("camera", doctor.camera_serials(a.number, a.which), a.number, a.name, a.replace))
        return 0
    if a.what == "seat":
        if a.number == "table" or a.which:
            raise SeatError("'table' and --which are for the cameras: add --camera")
        print(doctor.take_seat("gen3_lite", list(doctor.gen3_serials(login())), a.number, a.name, a.replace))
        return 0
    if a.pretend:
        print("(pretend robots: nothing real)")
        with doctor.pretend() as links:
            return doctor.show(doctor.look(links=links))
    return doctor.show(doctor.look(kept_login()))


def match(a) -> int:
    from edwin_real import camfind, camlook, others, whose

    if not a.go:
        raise ArmError("match: the arms open their fingers for it. Not without --go")
    found = [f for f in camfind.find() if f.realsense]
    if not found:
        raise CameraError("no RealSense is plugged in")
    with others.together(login(), go=True, logs=os.path.join(home_folder(), "logs"), name="match") as links:
        its = whose.match(links, found, lambda f: camlook.first(f, camlook.WARM_ALL))
    print(*whose.give_seats(its), sep="\n")
    left = [n for n in links if n not in its]
    print(f"not sure of arm {', '.join(map(str, left))}: './edwin look all' shows the pictures" if left else "every arm has its camera")
    return 1 if left else 0


def cameras(a) -> int:
    """``look``, ``cameras`` and ``light``: no arm in any of them."""
    from edwin_real import camlook, camtest, seats
    from edwin_real import cameras as C

    if a.what == "look":
        if a.number == "all":
            print(camlook.everyone())
            return 0
        shot, path = camlook.one(a.number, a.pretend, a.address)
        print(f"camera {a.number}: taken {shot.began - shot.asked:.2f} s after it was asked for. {path}")
        return 0
    there, here = C.Remote(), seats.taken("camera") or C.SEATS             # those somebody gave a seat: a table of three arms has four
    if a.what == "light":
        if there.alive():
            print(there.find_light())
            return 0
        from edwin_real import camfind

        mine = [x for x in here if x != "table"]
        if slow := camfind.crowded(mine):
            print(*(f"cameras {' and '.join(map(str, x))} share one slow link" for x in slow), sep="; ", end=": one is on at a time, so this takes about 3 minutes\n")
        with C.Cameras(mine, one=bool(slow)) as c:
            print(c.find_light())
        return 0
    if there.alive() and a.port == C.PORT:
        raise C.CameraError("the cameras' program is already on")
    with C.Cameras(here, pretend=a.pretend, one=a.one) as c:
        for s, x in c.state().items():
            print(f"camera {s}: {'ready' if a.one else x['state']}")
        if a.test:
            r = camtest.run(c, a.test, a.film or os.path.join(home_folder(), "films", time.strftime("test_%Y%m%d_%H%M%S")))
            return 1 if r["failed"] else 0
        if a.film:
            c.film(os.path.expanduser(a.film))
        srv = C.serve(c, a.port)
        print(f"on, at http://127.0.0.1:{a.port}. Ctrl+C ends it.", flush=True)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
    return 0


def closed(arm):
    """The fingers closed, for what the fingertips point at. Without --go it's only said."""
    if arm.go:
        move.shut(arm)


def shooter(a):
    """f(what it shows) -> (where this arm's picture is kept, the picture). On a stand-in: nothing to see."""
    from edwin_real import camlook
    from edwin_real import cameras as C

    def shoot(what=""):
        try:
            shot, path = camlook.one(a.arm, name=what)
            return path, shot.rgb
        except C.CameraError as e:
            print(f"no picture: {e}")
            return None, None

    return shoot if a.ip or a.seat else None


def do_pose(arm, a):
    """To where this arm waits and looks from, once, slowly, for somebody to watch the cable. It stays there."""
    from edwin_real import look

    if a.cable_ok:
        if not look.cable_seen(arm.serial):
            raise Refused(f"arm {a.arm} hasn't been where it looks from yet: do that first, watching the cable (pose)")
        look.note_cable(arm.serial, "free")
        print(f"noted: arm {a.arm}'s cable is fine where it looks from. Games may use it")
        return
    if not arm.guards.camera:
        raise Refused("add --camera: this pose is only for an arm with its camera on")
    p, take = the_place(a, False), shooter(a)
    move.go_home(arm, a.arm, a.speed)
    if arm.go:
        path, info = look.look(arm, p, lambda: take("look")[0] if take else None)
        look.note_cable(arm.serial, "tried")
        print(info, *([path] if path else []))
        print(f"it stays there. Was the cable free all the way? Then: --seat {a.arm} pose --cable-ok")


def do_cube(arm, a) -> int:
    from edwin_real import cube

    if arm.go and not arm.guards.camera and (a.ip or a.seat):
        raise Refused("add --camera: the arm's own camera takes a picture after each drop")
    r = cube.trips(arm, the_place(a, True), a.times, not a.empty, a.at, a.speed, None if a.empty else shooter(a))
    print(f"{r['drops']} of {2 * a.times} drops: {r['said']}" + (f". The cube is in {r['at']}" if r["at"] and not a.empty else ""))
    for x in filter(None, r["pictures"]):
        print(f"  {x}")
    return 0 if r["ok"] else 1


def run(a) -> int:
    if a.what in ("doctor", "seat"):
        return look_around(a)
    if a.what in ("look", "cameras", "light"):
        return cameras(a)
    if a.what == "match":
        return match(a)
    if a.what == "play":
        from edwin_real import table

        if a.ip or a.seat:
            raise SystemExit("play: the three arms find their seats by themselves. Without --seat and --ip")
        return table.play(a)
    if a.what == "llm":
        from edwin_real import free_llm

        return free_llm.start() if a.do == "start" else free_llm.stop()
    if a.what == "paper":
        if a.ruler is not None:
            again = pl.paper(a.ruler / sheet.RULER)
            print("".join(f"Arm {x} has to touch its marks again.\n" for x in again), end="")
        print(f"the sheet on the table: {100 * pl.printed():.1f} % of its size. Its 100 mm ruler is {sheet.RULER * pl.printed():.1f} mm long, two marks beside each other "
              f"are {2 * sheet.CORNER * pl.printed():.0f} mm apart")
        return 0
    if a.what == "show":
        from edwin_real import show

        return show.run(a)
    if a.what in ("turn", "reset", "screen"):
        from edwin_real import reset, turn

        if a.ip:
            raise SystemExit(f"{a.what}: the arms are found by their seats. Without --ip")
        return turn.run(a) if a.what == "turn" else reset.run(a) if a.what == "reset" else turn.watch(a.port, a.folder)
    if a.what == "arm1":
        from edwin_real import eye

        if a.do != "place":
            print(eye.off() if a.do == "off" else eye.put_back())
            return 0
        return eye.place(a.pretend, a.port, a.once, a.stand)
    if a.what == "pages":
        from edwin_real import pages

        return pages.run(login())
    if a.what == "stop":
        halt.say()
        if not (a.ip or a.seat):
            return halt.every(login())
    with connected(a) as arm:
        w = a.what
        if w == "read":
            print(f"Gen3 lite {arm.serial}, firmware {arm.firmware}")
            print(arm.read())
            if arm.zone_left():
                print("table zone     still on in the arm: 'zone off' takes it away")
            while a.every:
                time.sleep(a.every)
                print(arm.read())
        elif w == "joint":
            if a.quick and a.stop_after is None:
                raise SystemExit("--quick goes with --stop-after")
            arm.joint(a.number, a.degrees, a.speed, a.stop_after, a.quick)
        elif w == "joints":
            to = arm.read().q.copy()
            for k, x in enumerate(a.angles):
                to[k] = to[k] if x is None else x * DEG
            way.go(arm, to, a.speed, "to that joint pose")
        elif w == "home":
            if a.kinova:
                way.go(arm, arm.named_pose("Home"), a.speed, "to Kinova's Home")
            else:
                move.go_home(arm, a.arm, a.speed)
        elif w == "aside":
            move.go_aside(arm, a.arm, a.speed)
        elif w == "retract":
            move.fold(arm, a.speed, a.kinova)
        elif w == "holder":
            from edwin_real import look

            way.go(arm, lambda q, grip: look.collar_way(q, arm.guards, grip, a.speed), a.speed, "to where its camera is put on")
            print("the holder's camera half goes on top, whatever its plate says about joint 6: that one is turned now. Once it's on "
                  "and plugged in: 'look all' first, its picture must be upright. Then 'match', and --camera with every command")
        elif w == "grip":
            arm.gripper({"open": 0.0, "close": 1.0}[a.to] if a.to in ("open", "close") else model.grip_for(float(a.to) / 1000))
        elif w == "stop":
            still, text = halt.one(arm, a.arm)
            print(text)
            return 0 if still else 1
        elif w == "clear":
            arm.clear_fault()
            print("cleared")
            print(arm.read())
        elif w == "over":
            closed(arm)
            hand_over(arm, the_place(a, False), (0.0, 0.0), a.height / 1000, a.speed, "over the sheet's middle")
        elif w == "zone":
            if a.state == "on":
                arm.guards.floor = the_place(a, False).floor()
                arm.table_zone(a.height / 1000, keep=True)
            else:
                arm._need_go("taking the table's zone away")
                print("taken away" if arm.drop_zones() else "there was none of ours")
        elif w == "pose":
            do_pose(arm, a)
        elif w == "mark":
            do_mark(arm, a)
        elif w == "touch":
            return do_touch(arm, a)
        elif w == "hover":
            from fourarms.board import POCKETS
            from fourarms.plan import LEANS

            at = (1000 * pl.on_table(int(a.over))[:2] if int(a.over) in sheet.POINTS else None) if a.over.isdigit() else POCKETS.get(a.over)
            if at is None:
                raise Refused(f"no point and no pocket called {a.over}")
            closed(arm)
            hand_over(arm, the_place(a, True), np.array(at) / 1000, a.height / 1000, a.speed, f"over {a.over}", LEANS, grid=True)
        elif w == "cube":
            return do_cube(arm, a)
    return 0


def main(argv=None) -> int:
    a, more = parser().parse_known_args(argv)
    if more and a.what == "turn" and not any(x.startswith("-") for x in more):           # the arm's number after an option: turn ask --model NAME 4
        a.words, more = [*a.words, *more], []
    if more:
        parser().error(f"unrecognized arguments: {' '.join(more)}")
    if a.what in ("play", "turn", "reset", "show") and a.speed == 1.0 and "--speed" not in (sys.argv[1:] if argv is None else argv):
        a.speed = 3.0
    if a.seat:
        a.arm = a.seat
        a.place = a.place or os.path.join(home_folder(), f"place_{a.seat}.json")
    try:
        return run(a)
    except KeyboardInterrupt:
        print("stopped by Ctrl+C")
        return 130
    except (ArmError, Refused, BadPath, pl.BadMarks, SeatError, CameraError) as e:
        print(f"NO: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

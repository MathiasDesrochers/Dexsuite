"""The commands for one real Gen3 lite.

    python -m edwin_real read                          # on a stand-in arm: nothing real
    python -m edwin_real doctor                        # everything plugged into this PC, reading only
    python -m edwin_real --seat 1 read                 # the real arm of seat 1, reading only
    python -m edwin_real --seat 1 --go home            # the real one, moving

On franka2, ``~/edwin-coord/edwin`` stands for ``python -m edwin_real``. On a PC with one arm, ``--ip 192.168.1.10`` does
without seats.

Without ``--go`` a command checks everything and says what it would do; it sends nothing that moves the arm.
Ctrl+C stops the arm. In a Windows terminal, a click in the window selects text and the first Ctrl+C then only copies:
press it again. The Xbox pad's RB button stops the arm without this PC.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import numpy as np

from edwin_real import guards, home_folder, model, sheet, way
from edwin_real import place as pl
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.paths import BadPath, load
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
    p.add_argument("--arm", type=int, default=1, choices=(1, 2, 3, 4), help="which arm of the sim's table (default 1)")
    p.add_argument("--base-height", type=float, metavar="MM", help="the base's underside over the table, by a ruler: used "
                   "until the marks are done (default 0)")
    p.add_argument("--place", help="the arm's place, as 'mark 4' saved it (default: place.json in the home folder)")
    s = p.add_subparsers(dest="what", required=True, metavar="command")

    def cmd(name, text):
        return s.add_parser(name, help=text, description=text)

    c = cmd("doctor", "what's plugged in, which one is which, and is it well? Reads, never moves")
    c.add_argument("--pretend", action="store_true", help="on 4 pretend Gen3 lite and 4 pretend SO-101 boards")
    c = cmd("seat", "give the robot just plugged in its seat, 1 to 4: kept by its serial number. With --camera: a camera's")
    c.add_argument("number", type=a_seat, metavar="1-4 (or table, for the wide camera)")
    c.add_argument("--so101", action="store_true", help="an SO-101 (default: a Gen3 lite)")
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
    c = cmd("pose", "go to the arm's look pose for this board, slowly, and back: somebody watches the camera's cable")
    c.add_argument("board", help="the board: tictactoe, tictactoe4, connect4, shape")
    c.add_argument("--cable-ok", action="store_true", help="don't move: note that somebody saw this pose and the cable was fine")
    c.add_argument("--turned", choices=("right", "left"), help="the arm two players share, on a table with three arms: its look to this side")
    c = cmd("arm1", "the arm that only looks, its power off: its live picture, the outline the board must fill, which way to turn what; kept once it fits. "
                    "Then no other arm moves if it isn't there any more. 'arm1 off': stop watching it. 'arm1 folded': somebody folded it back as it was")
    c.add_argument("board", help="the board on the table: tictactoe, tictactoe4; or off, folded")
    c.add_argument("--fingers", choices=("closed", "open"), help="how its fingers are (default: as in the table's file)")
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
    c = cmd("home", "go to Kinova's Home")
    c.add_argument("--table", action="store_true", help="where the arms of a table for four wait, folded back. Its base must "
                   "be clamped: the weight hangs behind it")
    cmd("retract", "fold up: Kinova's Retract. The pose to switch it off from: it has no brakes")
    cmd("holder", "the hand level, the side its camera goes on facing up, where the other arms are farthest: to put the "
                  "camera's holder on or take it off")
    c = cmd("grip", "the gripper: open, close, or a width in mm")
    c.add_argument("to")
    cmd("stop", "stop the arm, from another terminal")
    cmd("clear", "clear a fault, after looking at why")
    c = cmd("zone", "the arm's own table zone, for when somebody drives it with the pad: on, or off. It stays until 'off'")
    c.add_argument("state", choices=("on", "off"))
    c.add_argument("--height", type=float, default=25.0,
                   help="mm: how low the gripper's centre may go; the closed fingertips are 28 mm lower (default 25)")
    c = cmd("over", "the hand straight down over the sheet's middle, fingers closed: ready for the marks")
    c.add_argument("--height", type=float, default=120.0, help="mm between the fingertips and the table (default 120)")
    c = cmd("mark", "the closed fingertips are on this mark: read where that is. 1 starts again; the last one gives the place")
    c.add_argument("number", type=int, choices=tuple(sheet.POINTS))
    cmd("touch", "the four marks without the pad: it goes over each one, the keyboard's arrows bring its fingertips onto it. Gives "
                 "its place")
    c = cmd("hover", "the closed fingertips over a mark or a spot: is the place right?")
    c.add_argument("over", help="1 to 4, C2 or C4")
    c.add_argument("--height", type=float, default=60.0, help="mm between the fingertips and the table (default 60)")
    c = cmd("move", "take the block at a spot and put it on another: do_move")
    c.add_argument("piece", nargs="?", default="red1")
    c.add_argument("to", nargs="?", default="C4")
    c.add_argument("--from", dest="at", default="C2", help="where the block is (default C2)")
    c.add_argument("--block", type=float, default=40.0, help="its width in mm (default 40)")
    c.add_argument("--height", type=float, default=0.0, help="the whole move this many mm higher (default 0)")
    c.add_argument("--empty", action="store_true", help="without a block")
    c = cmd("replay", "play a joint-path file written by the sim or by 'move'")
    c.add_argument("file")
    c.add_argument("--empty", action="store_true", help="without a block")
    c.add_argument("--to-start", action="store_true", help="only go to where the file starts")
    return p


MOVES = {"joint", "joints", "home", "retract", "holder", "grip", "over", "touch", "hover", "move", "replay", "pose"}      # these look at the other arms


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
    block = getattr(a, "block", 40.0) / 1000 if a.what in ("move", "replay") and not getattr(a, "empty", False) else None
    with StandIn(q=q, rate=4, block=block) as s:
        s.grip = s._grip_to = grip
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
        raise SystemExit("where the arm stands isn't known: do 'touch' first, or 'mark 1' to 'mark 4' with the pad")
    return pl.nominal(a.arm, None if a.base_height is None else a.base_height / 1000)


def leans_of(arm: int) -> tuple:
    """How far this arm's hand may lean outward for a cube (rad), the first that goes: on the square table (``table.json``)."""
    from edwin_sim import three_arms

    mine = pl.square_arm(arm)
    return three_arms.leans("square", mine) if mine else (0.0,)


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
    p = pl.solve(a.arm, got, ks)
    path = a.place or pl.default_path()
    p.save(path)
    print(f"{p}\nthe check mark was {1000 * p.check:.1f} mm off (4 allowed), the base leans {p.lean / DEG:.1f} deg. "
          f"Kept in {path}\nNow lift the hand with the pad.")


def do_touch(arm, a) -> int:
    from edwin_real import touch
    from edwin_real.move import table_home

    arm._need_go("touching the marks")
    with touch.Keyboard() as keys:
        if arm.read().grip < 0.95:
            arm.gripper(1.0)
        way.go(arm, table_home(), a.speed, "to where the table's arms wait")
        t = touch.Touch(arm, pl.nominal(a.arm, None if a.base_height is None else a.base_height / 1000), speed=a.speed)
        p = touch.drive(t, keys, a.place or pl.default_path())
        way.go(arm, table_home(), a.speed, "back to where the table's arms wait")
    return 0 if p else 1


def look_around(a) -> int:
    from edwin_real import boards, doctor, seats

    if a.what == "seat" and a.cam:
        print(doctor.take_seat("camera", doctor.camera_serials(a.number, a.which), a.number, a.name, a.replace))
        return 0
    if a.what == "seat":
        if a.number == "table" or a.which:
            raise SeatError("'table' and --which are for the cameras: add --camera")
        kind = "so101" if a.so101 else "gen3_lite"
        there = [b.serial for b in boards.find()] if a.so101 else list(doctor.gen3_serials(login()))
        print(doctor.take_seat(kind, there, a.number, a.name, a.replace))
        return 0
    if a.pretend:
        print("(pretend robots: nothing real)")
        with doctor.pretend() as (links, bs):
            return doctor.show(doctor.look(links=links, found=bs))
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
        with C.Cameras([x for x in here if x != "table"]) as c:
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


def do_pose(arm, a):
    """The look pose of a board, once, slowly, for somebody to watch the cable."""
    from edwin_real import cameras as C
    from edwin_real import eye, look, move

    mine = pl.square_arm(a.arm)
    alone = mine == 2 and not a.turned and eye.kept() is not None              # arm 1 looks for the other player: one look, from its own side
    if mine == 2 and not a.turned and not alone:
        raise Refused(f"two players share arm {a.arm}: say --turned right or --turned left. If arm 1's camera looks for one of them, place arm 1 first: "
                      f"./edwin arm1 {a.board}")
    if mine and mine != 2 and a.turned:
        raise Refused(f"arm {a.arm} plays for one player: without --turned")
    table = eye.TABLE if alone else "square" if mine else None
    q, name = look.pose(a.board, mine or a.arm, a.turned, table), look.board(a.board, a.turned, table)
    more = f" --turned {a.turned}" if a.turned else ""
    if a.cable_ok:
        if not look.cable_seen(arm.serial, name):
            raise Refused(f"arm {a.arm} hasn't been to {a.board}'s look pose yet: do that first, watching the cable")
        look.note_cable(arm.serial, name, "free")
        print(f"noted: arm {a.arm}'s cable is fine at {name}'s look pose. Games may use it")
        return
    if not arm.guards.camera:
        raise Refused("add --camera: this pose is only for an arm with its camera on")
    p = the_place(a, False)

    def shoot():
        from edwin_real import camlook

        input("at the look pose. Look at the cable, then Enter to go back: ") if sys.stdin.isatty() else time.sleep(3)
        try:
            return camlook.one(a.arm)[1]
        except C.CameraError as e:
            print(f"no picture: {e}")

    path, info = look.look(arm, move.planner_among(arm, p), p, q, shoot, speed=a.speed)
    print(info, *([path] if path else []))
    if arm.go:
        look.note_cable(arm.serial, name, "tried")
        print(f"was the cable free all the way? Then: --seat {a.arm} pose {a.board}{more} --cable-ok")


def run(a) -> int:
    if a.what in ("doctor", "seat"):
        return look_around(a)
    if a.what in ("look", "cameras", "light"):
        return cameras(a)
    if a.what == "match":
        return match(a)
    if a.what == "arm1":
        from edwin_real import eye

        if a.board in ("off", "folded"):
            print(eye.off() if a.board == "off" else eye.folded())
            return 0
        return eye.place(a.board, a.fingers, a.pretend, a.port, a.once)
    if a.what == "pages":
        from edwin_real import pages

        return pages.run(login())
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
            if a.table:
                from edwin_real.move import table_home

                way.go(arm, table_home(), a.speed, "to where the table's arms wait")
            else:
                way.go(arm, arm.named_pose("Home"), a.speed, "to Home")
        elif w == "retract":
            way.go(arm, arm.named_pose("Retract"), a.speed, "to Retract")
        elif w == "holder":
            from edwin_real import look

            way.go(arm, lambda q, grip: look.collar_way(q, arm.guards, grip, a.speed), a.speed, "to where its camera is put on")
            print("the holder's camera half goes on top, whatever its plate says about joint 6: that one is turned now. Once it's on "
                  "and plugged in: 'look all' first, its picture must be upright. Then 'match', and --camera with every command")
        elif w == "grip":
            arm.gripper({"open": 0.0, "close": 1.0}[a.to] if a.to in ("open", "close") else model.grip_for(float(a.to) / 1000))
        elif w == "stop":
            arm.stop()
        elif w == "clear":
            arm.clear_fault()
            print("cleared")
            print(arm.read())
        elif w == "over":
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
            from edwin_real import move

            xy = np.array(sheet.MARKS[int(a.over)]) / 1000 if a.over in "1234" else move.places().get(a.over)
            if xy is None:
                raise SystemExit(f"no mark or spot called {a.over}")
            hand_over(arm, the_place(a, True), xy, a.height / 1000, a.speed, f"over {a.over}", leans_of(a.arm))
        elif w == "move":
            from edwin_real.move import Block, RealTable

            t = RealTable({a.arm: arm}, {a.arm: the_place(a, False)}, {a.piece: Block(a.at, a.block / 1000)}, lean={a.arm: leans_of(a.arm)})
            keep = os.path.join(home_folder(), "last_move.json")
            r = t.do_move(a.arm, a.piece, a.to, a.height / 1000, not a.empty, a.speed, keep)
            print(r)
            return 0 if r["ok"] else 1
        elif w == "replay":
            from edwin_real.move import replay

            d = load(a.file)
            if a.to_start:
                arm.go_to(d["q_rad"][0], a.speed, "to the file's start")
            else:
                r = replay(arm, d, the_place(a, False), not a.empty, a.speed)
                print(r)
                return 0 if r["ok"] else 1
    return 0


def main(argv=None) -> int:
    a = parser().parse_args(argv)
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

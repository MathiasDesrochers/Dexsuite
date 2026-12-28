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

from edwin_real import guards, home_folder, model
from edwin_real import place as pl
from edwin_real.driver import Arm, ArmError
from edwin_real.guards import Refused
from edwin_real.paths import BadPath, load
from edwin_real.seats import SeatError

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


def parser():
    p = argparse.ArgumentParser(prog="python -m edwin_real", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", help="the real arm's address (by USB: 192.168.1.10). Without it: a stand-in arm")
    p.add_argument("--seat", type=int, choices=(1, 2, 3, 4), help="the real arm of this seat, found by its serial number "
                   "(Linux); it's also that arm of the table")
    p.add_argument("--go", action="store_true", help="really move. Without it nothing is sent")
    p.add_argument("--speed", type=float, default=1.0, help="1 (default): 10 deg/s and 50 mm/s at most; up to 4")
    p.add_argument("--camera", action="store_true", help="the camera and its collar are on the hand")
    p.add_argument("--arm", type=int, default=1, choices=(1, 2, 3, 4), help="which arm of the sim's table (default 1)")
    p.add_argument("--base-height", type=float, metavar="MM", help="the base's underside over the table, by a ruler: used "
                   "until the marks are done (default 0)")
    p.add_argument("--place", help="the arm's place, as 'mark 4' saved it (default: place.json in the home folder)")
    s = p.add_subparsers(dest="what", required=True, metavar="command")

    def cmd(name, text):
        return s.add_parser(name, help=text, description=text)

    c = cmd("doctor", "what's plugged in, which one is which, and is it well? Reads, never moves")
    c.add_argument("--pretend", action="store_true", help="on 4 pretend Gen3 lite and 4 pretend SO-101 boards")
    c = cmd("seat", "give the robot just plugged in its seat, 1 to 4: kept by its serial number")
    c.add_argument("number", type=int, choices=(1, 2, 3, 4))
    c.add_argument("--so101", action="store_true", help="an SO-101 (default: a Gen3 lite)")
    c.add_argument("--name", default="")
    c.add_argument("--replace", action="store_true", help="even if another robot had this seat")
    c = cmd("read", "where the arm is, its gripper, its faults")
    c.add_argument("--every", type=float, help="again every so many seconds, until Ctrl+C")
    c = cmd("joint", "turn one joint by a few degrees")
    c.add_argument("number", type=int)
    c.add_argument("degrees", type=float)
    c.add_argument("--stop-after", type=float, metavar="S", help="stop on purpose after S seconds: how far does it go on?")
    c.add_argument("--quick", action="store_true", help="with --stop-after: the emergency stop instead of the normal one")
    c = cmd("home", "go to Kinova's Home")
    c.add_argument("--table", action="store_true", help="where the arms of a table for four wait, folded back. Straight there: "
                   "it doesn't know about the other arms, so look")
    cmd("retract", "fold up: Kinova's Retract")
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
    c.add_argument("number", type=int, choices=(1, 2, 3, 4))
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


@contextlib.contextmanager
def connected(a, say=print):
    """The arm these commands talk to: the real one with ``--ip``, else a stand-in that starts where it was left."""
    logs = os.path.join(home_folder(), "logs")
    os.makedirs(logs, exist_ok=True)
    log = os.path.join(logs, time.strftime("%Y%m%d-%H%M%S-") + a.what + ("" if a.ip or a.seat else "-standin") + ".jsonl")
    g = guards.make(camera=a.camera)
    kw = dict(go=a.go, log=log, say=say, undo_dir=os.path.join(home_folder(), "undo"))
    if a.ip or a.seat:
        word = login()
        if a.seat:
            from edwin_real import doctor, seats, usb

            want = seats.serial_at("gen3_lite", a.seat)
            if want is None:
                raise ArmError(f"no arm has seat {a.seat} yet: plug it in, then './edwin seat {a.seat}'")
            plug = doctor.gen3_serials(word).get(want)
            if plug is None:
                raise ArmError(f"the arm of seat {a.seat} doesn't answer: run './edwin doctor'")
            kw.update(plug=plug, expect=want)
        with Arm(a.ip or usb.ARM_IP, word, g, **kw) as arm:
            yield arm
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
        print(f"{p} (marks of {p.when})")
        return p
    if needed:
        raise SystemExit("where the arm stands isn't known yet: do 'mark 1' to 'mark 4' first")
    return pl.nominal(a.arm, None if a.base_height is None else a.base_height / 1000)


def hand_over(arm, p: pl.Place, xy, height: float, speed: float, what: str):
    """The closed fingertips ``height`` m over a point of the table, the hand straight down, its long side along x."""
    from edwin_real import move

    G, _, _ = move._sim()
    planner = move.planner(p)
    s = arm.read()
    if s.grip < 0.95:
        raise Refused("close the gripper first (grip close)")
    at = np.array([xy[0], xy[1], height + model.TIP_CLOSED])
    qs = [q for yaw in (0.0, np.pi) for q in planner.solutions(at, G.hand_down(yaw))]
    qs.sort(key=lambda q: np.abs(q - s.q).max())
    for q in qs:
        path, _ = planner.connect(s.q, q, G.GRIP_CLOSED)
        if path is None:
            continue
        from edwin_real.paths import Path

        with move.near_the_table(arm, p, height):
            return arm.follow(Path(np.arange(len(path)) * 1e-3, np.array(path), what, {"no_times": True}), speed, what)
    raise Refused(f"{what}: no way there found from where the arm is; go Home first")


def do_mark(arm, a):
    """One mark at a time, kept in a file between two commands."""
    import json

    from edwin_real import sheet

    k, kept = a.number, os.path.join(home_folder(), "marks.json")
    got = {}
    if k != 1 and os.path.exists(kept):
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
    left = [i for i in sheet.MARKS if i not in got]
    if left:
        print(f"lift the hand, then mark {left[0]}")
        return
    p = pl.solve(a.arm, got)
    path = a.place or pl.default_path()
    p.save(path)
    print(f"{p}\nthe check mark was {1000 * p.check:.1f} mm off (4 allowed), the base leans {p.lean / DEG:.1f} deg. "
          f"Kept in {path}\nNow lift the hand with the pad.")


def look_around(a) -> int:
    from edwin_real import boards, doctor, seats

    if a.what == "seat":
        kind = "so101" if a.so101 else "gen3_lite"
        there = [b.serial for b in boards.find()] if a.so101 else list(doctor.gen3_serials(login()))
        print(doctor.take_seat(kind, there, a.number, a.name, a.replace))
        return 0
    if a.pretend:
        print("(pretend robots: nothing real)")
        with doctor.pretend() as (links, bs):
            return doctor.show(doctor.look(links=links, found=bs))
    return doctor.show(doctor.look(kept_login()))


def run(a) -> int:
    if a.what in ("doctor", "seat"):
        return look_around(a)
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
        elif w == "home":
            if a.table:
                from edwin_real.move import table_home

                arm.go_to(table_home(), a.speed, "to where the table's arms wait")
            else:
                arm.home(a.speed)
        elif w == "retract":
            arm.retract(a.speed)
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
        elif w == "mark":
            do_mark(arm, a)
        elif w == "hover":
            from edwin_real import move, sheet

            xy = np.array(sheet.MARKS[int(a.over)]) / 1000 if a.over in "1234" else move.places().get(a.over)
            if xy is None:
                raise SystemExit(f"no mark or spot called {a.over}")
            hand_over(arm, the_place(a, True), xy, a.height / 1000, a.speed, f"over {a.over}")
        elif w == "move":
            from edwin_real.move import Block, RealTable

            t = RealTable({a.arm: arm}, {a.arm: the_place(a, False)}, {a.piece: Block(a.at, a.block / 1000)})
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
    except (ArmError, Refused, BadPath, pl.BadMarks, SeatError) as e:
        print(f"NO: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

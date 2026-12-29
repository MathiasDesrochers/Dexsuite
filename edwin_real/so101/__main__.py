"""The commands for one real SO-101.

    python -m edwin_real.so101 look                                       # what's plugged in; moves nothing
    python -m edwin_real.so101 --seat 1 read                              # the real arm of seat 1, reading only
    python -m edwin_real.so101 --seat 1 --go home                         # moving
    python -m edwin_real.so101 read                                       # without --seat: a stand-in arm, nothing real

Without ``--go`` a command checks everything and says what it would do; it sends nothing. Ctrl+C, or Enter in the window where
``stopkey`` runs, stops the arm: it holds its pose. Only ``off`` lets it go.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np

from edwin_real.driver import ArmError, NoGo
from edwin_real.guards import Refused
from edwin_real.paths import BadPath
from edwin_real.place import BadMarks, Place
from edwin_real.so101 import angles as an
from edwin_real.so101 import folder, guards, model, pretend
from edwin_real.so101 import place as pl
from edwin_real.so101.driver import Arm, ask_stop

DEG = model.DEG


def parser():
    p = argparse.ArgumentParser(prog="python -m edwin_real.so101", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seat", type=int, choices=(1, 2, 3, 4), help="the real arm of this seat of the table, found by its board's "
                   "serial number (seats: './edwin seat N --so101'). Without it: a stand-in arm")
    p.add_argument("--port", help="the real arm on this serial port, instead of --seat")
    p.add_argument("--arm", type=int, default=1, choices=(1, 2, 3, 4), help="with --port or a stand-in: which seat it has (1)")
    p.add_argument("--go", action="store_true", help="really do it. Without it nothing is sent")
    p.add_argument("--speed", type=float, default=1.0, help="1 (default): 15 deg/s and 50 mm/s at most; up to 4")
    p.add_argument("--base-height", type=float, metavar="MM", help="the underside of the arm's base over the table, by a ruler: "
                   "used until the marks are done (default 130, the sim's riser)")
    p.add_argument("--others", default="", help="the other arms that stand at the table, e.g. 2,3,4: the move keeps clear of them")
    s = p.add_subparsers(dest="what", required=True, metavar="command")

    def cmd(name, text):
        return s.add_parser(name, help=text, description=text)

    cmd("look", "every SO-101 board that's plugged in, its motors, its supply")
    c = cmd("read", "where the arm is, its load, heat and supply")
    c.add_argument("--every", type=float, help="again every so many seconds, until Ctrl+C")
    cmd("angles", "take the arm's angles from the calibration its motors hold (writes a file on this PC, nothing in the arm)")
    c = cmd("calibrate", "LeRobot's calibration, written in the motors, motors off: middle, then travel. Or back, or from a file")
    c.add_argument("step", choices=("middle", "travel", "back", "file"))
    c.add_argument("--seconds", type=float, default=45.0, help="travel: how long you have to move every joint end to end (45)")
    c.add_argument("--file", help="file: one of LeRobot's calibration files")
    c = cmd("pose", "is the arm, held by hand, in pose 1, 2 or 3? The check that its angles are right")
    c.add_argument("number", type=int, choices=tuple(an.POSES))
    c = cmd("flip", "this joint turns the other way: note it, and do the poses again")
    c.add_argument("joint", choices=an.NAMES)
    cmd("draw", "draw the arm as it's read, to a file")
    cmd("on", "switch the motors on: it holds where it is. Somebody holds it first")
    c = cmd("off", "switch the motors off: THE ARM FALLS unless it's folded ('rest') or held")
    c.add_argument("--held", action="store_true", help="somebody is holding it")
    c = cmd("joint", "turn one joint by a few degrees")
    c.add_argument("which")
    c.add_argument("degrees", type=float)
    c.add_argument("--stop-after", type=float, metavar="S", help="stop on purpose after S seconds")
    cmd("home", "go Home: upright over its base")
    cmd("rest", "fold up: then it can be switched off")
    c = cmd("grip", "the gripper: open, close, or a width in mm")
    c.add_argument("to")
    c = cmd("mark", "motors off, the closed fingertips held on this mark: read it. 1 starts again; the last one gives the place")
    c.add_argument("number", type=int, choices=(1, 2, 3, 4))
    c = cmd("hover", "the closed fingertips over a mark or a spot: is the place right?")
    c.add_argument("over", help="1 to 4, C2, C4 or any place of the board")
    c.add_argument("--height", type=float, default=40.0, help="mm over the table (default 40)")
    c = cmd("move", "take the cube at a spot and put it on another: do_move")
    c.add_argument("piece", nargs="?", default="red1")
    c.add_argument("to", nargs="?", default="C4")
    c.add_argument("--from", dest="at", default="C2", help="where the cube is (default C2)")
    c.add_argument("--cube", type=float, default=22.0, help="its width in mm (default 22)")
    c.add_argument("--height", type=float, default=0.0, help="the whole move this many mm higher (default 0)")
    c.add_argument("--empty", action="store_true", help="without a cube")
    c.add_argument("--board", default="shape", choices=("shape", "tictactoe", "tictactoe4"), help="whose places (default shape)")
    c.add_argument("--picture", help="draw it to this SVG file")
    c = cmd("replay", "play a joint-path file written by 'move' or by the sim")
    c.add_argument("file")
    c.add_argument("--empty", action="store_true")
    cmd("stop", "stop every SO-101 this PC is moving. They hold their pose")
    cmd("stopkey", "a window to keep open: Enter stops every SO-101")
    return p


def _keep(a):
    return os.path.join(folder(), "standin.npz")


@contextlib.contextmanager
def connected(a, say=print):
    """The arm these commands talk to: the real one with ``--port``, else a stand-in that is where it was left."""
    logs = os.path.join(folder(), "logs")
    os.makedirs(logs, exist_ok=True)
    kw = dict(go=a.go, say=say, log=os.path.join(logs, time.strftime("%Y%m%d-%H%M%S-") + f"arm{a.arm}-{a.what}.jsonl"))
    ang = an.Angles.load(a.arm)
    if a.port:
        from edwin_real.so101.look import board_of

        with Arm(a.port, ang, guards.make(), board=board_of(a.port), **kw) as arm:
            yield arm
        return
    from edwin_real.so101.standin import FastClock, StandIn

    say("(a stand-in arm: nothing real. --seat N for a real one)")
    c = FastClock()
    with StandIn(clock=c) as s:
        if os.path.exists(_keep(a)):
            with np.load(_keep(a)) as z:
                s.q[:] = z["q"]
                for m, x in zip(s.mem, z["mem"]):
                    m[:] = x.tobytes()
        s.block = getattr(a, "cube", 22.0) / 1000 if a.what in ("move", "replay") and not a.empty and not getattr(a, "height", 0) else None
        s.held = not s._get(0, "torque_on")                      # it's always in somebody's hands
        if s.held:
            _hands(s, c, a)
        try:
            with Arm(s.port, ang, guards.make(), clock=c, **kw) as arm:
                yield arm
        finally:
            np.savez(_keep(a), q=s.q, mem=np.array([np.frombuffer(bytes(m), np.uint8) for m in s.mem]))


def _hands(s, c, a):
    """What you'd do with your hands, done to the stand-in: so every command can be tried here first."""
    if a.what == "pose":
        want = an.POSES[a.number][1]
        s.hand(np.clip(np.where(np.isnan(want), s.q, want), model.LO, model.HI))
    elif a.what == "mark":
        from edwin_real.so101.move import Planner

        q = pl.by_hand(Planner(pl.nominal(a.arm)), a.number, np.random.default_rng(a.number), 1.0, 2.0)
        s.hand([*q, model.CLOSED])
    elif a.what == "calibrate":
        middle = 0.5 * (model.LO + model.HI)
        s.hand(middle)
        if a.step == "travel":
            for k in range(6):
                for n, x in enumerate((s.lo[k], s.hi[k], middle[k])):
                    q = middle.copy()
                    q[k] = x
                    c.at(1.0 + 3 * k + n, lambda q=q: s.hand(q))


def the_place(arm: int, needed: bool, height=None) -> Place:
    path = pl.path(arm)
    if os.path.exists(path):
        p = Place.load(path)
        print(f"{p} (marks of {p.when})")
        return p
    if needed:
        raise SystemExit(f"where arm {arm} stands isn't known yet: 'mark 1' to 'mark 4' first")
    return pl.nominal(arm, None if height is None else height / 1000)


def _others(a) -> dict:
    ks = [int(x) for x in a.others.split(",") if x.strip()]
    return {k: (Place.load(pl.path(k)) if os.path.exists(pl.path(k)) else pl.nominal(k)) for k in ks if k != a.arm}


def _write(name: str, svg: str) -> str:
    path = name if os.path.dirname(name) else os.path.join(folder(), name)
    with open(path, "w", newline="\n", encoding="utf8") as f:
        f.write(svg)
    return path


def do_calibrate(arm, a):
    """LeRobot's own calibration, with its numbers, so that LeRobot finds this arm calibrated too."""
    if arm.read().on.any():
        raise Refused("the motors are on: calibrating is done with the motors off")
    arm._need_go("writing a calibration in the motors")
    before = an.read_motors(arm.bus)
    print(f"what the motors held before is kept in {an.keep_old(a.arm, before)}")
    if a.step == "middle":
        got = an.set_middle(arm.bus)
        print("noted as the middle of every joint. Now: calibrate travel")
        arm.log("calibrate middle", got=got)
        return
    if a.step == "travel":
        print(f"move every joint, one after the other, from one end to the other. You have {a.seconds:.0f} s", flush=True)
        lo, hi = np.full(6, 9999), np.full(6, -1)
        t0 = said = arm.clock.now()
        while arm.clock.now() - t0 < a.seconds:
            p = arm.read().steps
            lo, hi = np.minimum(lo, p), np.maximum(hi, p)
            if arm.clock.now() - said > 5:
                said = arm.clock.now()
                print("so far (deg):  " + "  ".join(f"{n} {(h - w) * 360 / 4096:.0f} of {t:.0f}" for n, w, h, t in
                                                   zip(an.NAMES, lo, hi, an.TRAVEL)), flush=True)
            arm.clock.sleep(0.02)
        new = {n: {"offset": before[n]["offset"], "min_limit": int(lo[k]), "max_limit": int(hi[k])} for k, n in enumerate(an.NAMES)}
        no = an.travel_problems(new)
        if no:
            raise Refused("; ".join(no) + ". Nothing was written: 'calibrate travel' again (or 'middle' first)")
    else:
        path = a.file if a.step == "file" else os.path.join(folder(), f"arm{a.arm}_motors_before.json")
        if not path:
            raise SystemExit("calibrate file --file <LeRobot's file>")
        with open(path) as f:
            new = an.from_lerobot(json.load(f))
    an.write_motors(arm.bus, new)
    path = os.path.join(folder(), f"arm{a.arm}_lerobot.json")
    with open(path, "w") as f:
        json.dump(an.lerobot_file(new), f, indent=4)
    arm.log("calibrated", new=new)
    print(f"written in the motors, and as LeRobot's file: {path}. Now: angles")


def do_pose(arm, a):
    ang = arm.angles
    if ang is None:
        raise Refused("'angles' first")
    if ang.same_arm(arm.motors, arm.board):
        raise Refused("; ".join(arm.trouble))
    r = an.check_pose(a.number, arm.read().q)
    print(r)
    from edwin_real.so101 import draw

    print("drawn in " + _write(f"arm{a.arm}_pose{a.number}.svg", draw.pose(r.q)))
    arm.log("pose", number=a.number, q=r.q, ok=r.ok, flipped=r.flipped, wrong=r.wrong)
    if r.ok:
        ang.poses[str(a.number)] = time.strftime("%Y-%m-%d %H:%M")
        ang.save()
        left = [k for k in an.POSES if str(k) not in ang.poses]
        print(f"pose {a.number} is right. " + (f"Next: pose {left[0]}" if left else "All three are right: this arm's angles are checked"))
        return 0
    ang.poses.pop(str(a.number), None)
    ang.save()
    if r.flipped:
        print(f"{', '.join(r.flipped)} turns the other way than an SO-101 should. If the arm really is in this pose: flip {r.flipped[0]}")
    if r.wrong:
        print(f"{', '.join(r.wrong)}: not where the pose says. Hold the arm like the pose and try again; if it is, calibrate it again")
    return 1


def do_mark(arm, a):
    """One mark at a time, kept in a file between two commands."""
    if arm.trouble:
        raise Refused("; ".join(arm.trouble))
    kept, got = os.path.join(folder(), f"arm{a.arm}_marks.json"), {}
    if a.number != 1 and os.path.exists(kept):
        with open(kept) as f:
            d = json.load(f)
        if time.time() - d["t"] < 3600 and d["zero"] == arm.angles.zero.tolist():
            got = {int(k): np.array(v) for k, v in d["q"].items()}
    got[a.number] = pl.touch(arm)
    arm.log("mark", mark=a.number, q=got[a.number])
    with open(kept, "w") as f:
        json.dump({"t": time.time(), "zero": arm.angles.zero.tolist(), "q": {k: v.tolist() for k, v in got.items()}}, f)
    print(f"mark {a.number} read; the fingers lean {model.tilt(got[a.number]) / DEG:.0f} deg by my account")
    left = [k for k in pl.sheet.MARKS if k not in got]
    if left:
        print(f"next: mark {left[0]}")
        return
    p, add, fit = pl.solve(a.arm, got)
    ang = arm.angles
    ang.zero[:5] -= ang.way[:5] * add / an.TURN
    ang.marks = p.when
    ang.save()
    p.save(pl.path(a.arm))
    os.remove(kept)
    arm.log("place", pos=p.pos, yaw=p.yaw, **fit)
    print(f"{p}\nthe marks fit to {max(fit['left_mm']):.1f} mm; the three first ones foresaw the fourth to {fit['foresaw_mm']:.1f} mm "
          f"(10 allowed). The joints' zeros were off by {', '.join(f'{x:.1f}' for x in fit['zeros_deg'])} deg: corrected.")


def do_hover(arm, a):
    from edwin_real.so101 import move as mv
    from edwin_real.so101.paths import through

    p = the_place(a.arm, True)
    where = {**{str(k): np.array(v) / 1000 for k, v in pl.sheet.MARKS.items()}, **mv.places()}
    if a.over not in where:
        raise SystemExit(f"no mark or place called {a.over}")
    s = arm.read()
    if model.width(s.q[5]) > 0.005:
        raise Refused("close the gripper first (grip close)")
    if np.abs(s.q[:5] - model.HOME).max() > mv.AT_HOME:
        raise Refused("'home' first")
    planner = mv.Planner(p, _others(a))
    at = np.r_[where[a.over], a.height / 1000]
    for y in np.arange(4) * np.pi / 2:
        planner.way, planner.target = [planner.home[:5].copy()], np.r_[model.HOME, model.CLOSED]
        ok, why = planner.go_to(at, float(y), model.FOOT)
        if ok:
            break
    else:
        raise Refused(f"over {a.over}: {why}")
    with mv.near_the_table(arm, p, a.height / 1000 - 0.005):
        arm.follow(through(planner.way), a.speed, f"over {a.over}, {a.height:.0f} mm up")


def do_move(arm, a) -> int:
    from edwin_real.so101 import move as mv
    from edwin_real.so101 import paths

    here = the_place(a.arm, False, a.base_height)
    t = mv.RealTable({a.arm: arm}, {a.arm: here}, {} if a.what == "replay" else {a.piece: mv.Block(a.at, a.cube / 1000)},
                     getattr(a, "board", "shape"))
    if a.what == "replay":
        with open(a.file) as f:
            r = mv.play(arm, paths.from_file(json.load(f)), here, not a.empty, a.speed)
    else:
        t._planners[a.arm] = mv.Planner(here, _others(a))
        keep = os.path.join(folder(), f"arm{a.arm}_last_move.json")
        r = t.do_move(a.arm, a.piece, a.to, a.height / 1000, not a.empty, a.speed, keep)
        if a.picture:
            from edwin_real.so101 import draw

            m = mv.plan_move(t.planner(a.arm), a.piece, {a.piece: mv.Block(a.at, a.cube / 1000)}, a.to, a.height / 1000, a.board)
            print("drawn in " + _write(a.picture, draw.move(m, here, mv.places(a.board), a.speed)))
    print(f"{'OK' if r['ok'] else 'NO'}: {r['reason']}")
    return 0 if r["ok"] else 1


def _stop_all():
    """The real ones and the stand-ins: whoever presses stop doesn't have to know which it is."""
    for x in (True, False):
        pretend(x)
        ask_stop()


def run(a) -> int:
    w = a.what
    if w == "look":
        from edwin_real.so101.look import boards, look

        found = boards()
        if not found:
            print("no SO-101 board is plugged in (by USB)")
        for b in found:
            s = look(b.port, b.serial)
            print(f"{'OK ' if s.ok else 'BAD'} {b.port}  board {b.serial or 'without a serial number'} ({b.chip})")
            for x in s.lines:
                print(f"      {x}")
        return 0
    if w == "stop":
        _stop_all()
        print("asked every SO-101 to stop. They hold their pose; the motors stay on")
        return 0
    if w == "stopkey":
        print("STOP WINDOW: keep it in front. Enter stops every SO-101; they hold their pose. Ctrl+C closes this window.")
        while True:
            if not sys.stdin.readline():
                return 0
            _stop_all()
            print(time.strftime("%H:%M:%S") + "  STOP sent to every arm")
    with connected(a) as arm:
        if w == "read":
            for t in arm.trouble:
                print(f"note: {t}")
            print(arm.read())
            while a.every:
                time.sleep(a.every)
                print(arm.read())
        elif w == "angles":
            x = an.from_motors(a.arm, arm.motors, arm.board)
            print(f"kept in {x.save()}. Now the three poses, motors off:")
            for k, (text, _) in an.POSES.items():
                print(f"  {k}: {text}")
        elif w == "calibrate":
            do_calibrate(arm, a)
        elif w == "pose":
            return do_pose(arm, a)
        elif w == "flip":
            if arm.angles is None:
                raise Refused("'angles' first")
            an.flip(arm.angles, a.joint).save()
            print(f"{a.joint} is noted as turning the other way. Now the three poses again")
        elif w == "draw":
            from edwin_real.so101 import draw

            print(_write(f"arm{a.arm}_now.svg", draw.pose(arm.read().q)))
        elif w == "on":
            arm.on()
        elif w == "off":
            arm.off(a.held)
        elif w == "joint":
            arm.joint(a.which, a.degrees, a.speed, a.stop_after)
        elif w in ("home", "rest"):
            getattr(arm, w)(a.speed)
        elif w == "grip":
            arm.gripper({"open": model.angle_for(0.060), "close": arm.guards.lo[5]}[a.to] if a.to in ("open", "close")
                        else model.angle_for(float(a.to) / 1000))
        elif w == "mark":
            do_mark(arm, a)
        elif w == "hover":
            do_hover(arm, a)
        elif w in ("move", "replay"):
            return do_move(arm, a)
    return 0


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    pretend(not (a.port or a.seat))
    try:
        if a.seat:
            from edwin_real.so101.look import port_of

            a.arm = a.seat
            if a.what not in ("look", "stop", "stopkey"):
                a.port = port_of(a.seat)
        return run(a)
    except KeyboardInterrupt:
        print("stopped by Ctrl+C")
        return 130
    except (ArmError, NoGo, Refused, BadPath, BadMarks) as e:
        print(f"NO: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

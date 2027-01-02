"""``./edwin stop``, typed in another terminal than the one that moves an arm. Two ways at once, so that one is enough:

- **A note in the home folder.** A program that moves an arm looks at it before each move and 20 times a second during one (``driver.py``): it stops
  its arm as Ctrl+C does, and moves nothing more. So a stop typed between two moves counts too. What's started later isn't concerned.
- **Kinova's stop, to every arm that answers,** whoever moves it. Then a look: does each one stand still?
"""

from __future__ import annotations

import contextlib
import os
import time

import numpy as np

from edwin_real import home_folder, model

NOTE = "stop"                # its name: ``franka2/edwin`` writes it too, before Python has even started
LOOK = 0.5                   # s it's watched after the stop: a path sent just before may start only then
MOVED = 0.5 * model.DEG      # more than this meanwhile: it moves again


def say():
    """To every program here that moves an arm: stop it, and move nothing more."""
    with open(os.path.join(home_folder(), NOTE), "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


def said() -> int:
    """When that was last said (0: never). Only to see if it was said again since."""
    with contextlib.suppress(OSError):
        return os.stat(os.path.join(home_folder(), NOTE)).st_mtime_ns
    return 0


def one(arm, n) -> tuple[bool, str]:
    """Arm ``n``, whatever moves it: (it stands still, what to tell)."""
    from edwin_real.driver import POLL, ArmError, LinkLost

    far = [0.0, 0.0]                                             # how far it went on: deg, mm at the hand

    def stop(f):
        r = f()
        far[0], far[1] = far[0] + r.get("deg", 0.0), far[1] + r.get("hand_mm", 0.0)

    try:
        try:
            stop(arm.stop)
        except LinkLost:
            raise
        except ArmError:                                         # it may refuse that in fault: then it stands still already
            if not arm.read().still:
                stop(arm.quick_stop)
        q, t0 = arm.read().q, time.time()
        while time.time() - t0 < LOOK:
            time.sleep(POLL)
            if np.abs(arm.read().q - q).max() > MOVED:
                stop(arm.quick_stop)
                break
        s = arm.read()
    except LinkLost:
        raise
    except ArmError as e:
        return False, f"arm {n} STILL MOVES ({e}). RB on its pad, or its power switch: then it comes down slowly"
    return True, (f"arm {n} stands still" + (f". It went on for {far[0]:.1f} deg, {far[1]:.0f} mm at the hand" if far[0] > 0.3 else "")
                  + (f". It's in fault, as after any quick stop: see why it was stopped, then ./edwin --seat {n} --go clear" if s.faults else ""))


def every(login, say=print) -> int:
    """Every arm that answers, all at once. 0: each one of them stands still."""
    from concurrent.futures import ThreadPoolExecutor

    from edwin_real import guards, others, seats, usb
    from edwin_real.driver import Arm, ArmError

    logs = os.path.join(home_folder(), "logs")
    os.makedirs(logs, exist_ok=True)

    def at(plug: str) -> tuple:
        """(its serial number, its state, it stands still, what to tell)"""
        serial, n = "", f"on the plug {plug}"
        try:
            with Arm(usb.ARM_IP, login, guards.Guards(), plug=plug, say=lambda *_: None,
                     log=os.path.join(logs, time.strftime(f"%Y%m%d-%H%M%S-stop-{plug}.jsonl"))) as arm:
                serial = arm.serial
                n = seats.seat_of("gen3_lite", serial) or f"{serial}, which has no seat,"
                still, text = one(arm, n)
                return serial, arm.read(), still, text
        except Exception as e:                                   # one that fails doesn't keep the others from being stopped
            return serial, None, False, f"arm {n}: NOT stopped from here: {e if isinstance(e, ArmError) else repr(e)}"

    plugs = [p.name for p in usb.plugs() if p.ours and p.addressed]
    with ThreadPoolExecutor(max(1, len(plugs))) as pool:
        got = sorted(pool.map(at, plugs), key=lambda x: (not x[2], x[3]))
    for serial, s, _, text in got:
        say(text)
        if s is not None:
            others.saw(serial, s)
    there = {x[0] for x in got if x[0]}
    if not there:
        say("NO: no real arm answers, so none was stopped from here. A program of this PC that moves one has been told, and stops it by itself. To be sure: Ctrl+C in "
            "its terminal, RB on the pad, or the arm's power switch: then it comes down slowly")
        return 1
    if off := [n for n in seats.seats_for("gen3_lite") if (x := seats.serial_at("gen3_lite", n)) and x not in there]:
        say(f"no answer from arm {' and '.join(map(str, off))}: off, or its cable is out")
    say("What was moving an arm moves nothing more. Look, then type the next line")
    return 0 if all(x[2] for x in got) else 1

# edwin_real: one real Kinova Gen3 lite

The LLM asks for one thing, `do_move(arm, piece, place)`. This package does it on a real arm, with the sim's own planner
and the sim's names. Everything also runs on a stand-in arm, a local server that speaks Kinova's protocol.

**Nothing here has moved a real arm yet.** What only a real arm can tell is listed at the end.

## Install
Python 3.11, in an environment of its own: see `requirements.txt` (Kinova's API needs an old `protobuf`). The API is
Kinova's `kortex_api` 2.3.0, made for a Gen3 lite with firmware 2.3.x; with another firmware the code reads the arm and
refuses to move it.

## Use
```
python -m edwin_real read                         # without --ip: a stand-in arm
python -m edwin_real --ip 192.168.1.10 read       # the real one (this is its address by USB)
python -m edwin_real --ip 192.168.1.10 home       # checks, says what it would do, sends nothing
python -m edwin_real --ip 192.168.1.10 --go home  # moves
```
In the order they are used at an arm: `read`, `joint 6 5`, `home`, `grip open`, `grip close`, `zone on`, `over`, `mark 1` to
`mark 4`, `zone off`, `hover C2`, `move --height 150 --empty`, `move --empty`, `move`. Also `stop` (from another
terminal), `clear`, `retract`, `replay <file>`. `python -m edwin_real <command> --help` for each.

The arm's login is never in this repo: `EDWIN_ARM_LOGIN` (`user:password`), or `login.txt` in the home folder, or typed.
The home folder (`EDWIN_REAL_HOME`, else `~/edwin-real`) also keeps the arm's place, the logs and the last move.

From code:
```python
from edwin_real import guards
from edwin_real.driver import Arm
from edwin_real.move import Block, RealTable
from edwin_real.place import Place

with Arm(ip, login=(user, word), guards=guards.make(), go=True) as arm:
    table = RealTable({1: arm}, {1: Place.load("place.json")}, {"red1": Block("C2")})
    table.do_move(1, "red1", "C4")
```

## What it holds to
- No `--go`, no command: nothing that moves the arm, its gripper or its settings.
- Slow: 10 deg/s per joint and 50 mm/s at the hand; `--speed` up to 4 times that, still under Kinova's own limits.
- Before a path is sent: it starts where the arm is; no jump; 3 deg inside every joint limit; nothing but the base closer
  than 50 mm to the table; the arm doesn't hit itself; speeds and accelerations. Then the arm's own check of it. During a
  `move`, and only once the four marks have said where the table is, the 50 mm become 5.
- While it moves, 20 times a second: a fault, off its path, too low: stopped.
- Ctrl+C, an error, a crash: the arm is stopped and the session closed. The program killed or the cable out: the arm is
  told, when we connect, to stop by itself after 1 s without news.
- It never clears a fault by itself, and it puts back every setting it changes.

Kinova's protection zones only work when the arm is driven in straight lines (the Xbox pad, the web page), not in the
joint paths used here. `zone on` is for the pad; for our own paths `guards.py` checks the table.

## Where the arm is
`python -m edwin_real.sheet <folder>` writes the marks sheet (Letter and A4), to print at 100 %. The closed fingertips touch
its four marks, driven there with the Xbox pad; three give the base's place and turn, the fourth checks them (4 mm).
`python -m edwin_real.place` says how good that is with 1 mm of noise on every reading.

## Files
`driver.py` the arm · `guards.py` what a path must pass · `paths.py` joint-path files and their slowing down · `model.py`,
`shape.py`, `body.py` the arm on paper · `place.py`, `sheet.py` the marks · `move.py` the move · `standin.py` the stand-in ·
`draw.py` a move in pictures · `tests/` (`python -m pytest edwin_real/tests`, about 3 minutes, no arm).

## Not known until a real arm says
- How far it goes on after a normal stop: Kinova's release notes say "significantly far". `joint 1 20 --stop-after 1` measures
  it, with `--quick` for the emergency stop.
- That it holds its pose after an emergency stop from here or from the pad's RB, and that it stops by itself when the
  cable comes out.
- The gripper: its widths come from the meshes, and Kinova gives no force.
- How well it follows a path, and where its fingertips really are: the model's arm is perfect, a real one isn't.

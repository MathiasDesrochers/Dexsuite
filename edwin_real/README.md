# edwin_real: real Kinova Gen3 lite, one or four

The LLM asks for one thing, `do_move(arm, piece, place)`. This package does it on real arms, with the sim's own planner
and the sim's names. Everything also runs on stand-in arms, local servers that speak Kinova's protocol. It also runs the
table's five cameras: one on each arm's hand, a wide one over the table.

**First move of a real arm: 29 Dec 2026,** one joint by 22 degrees, on firmware 2.1.1. Everything else still ran on stand-ins
only; what only a real arm can tell is listed at the end.

## On franka2, the robots' PC
Everything is in `~/edwin-coord/`, and `edwin` stands for `python -m edwin_real`:
```
cd ~/edwin-coord
./edwin doctor             # what's plugged in, which one is which, is it well. Reads, never moves
./edwin seat 1             # the arm just plugged in gets seat 1, by its serial number (--so101 for an SO-101)
./edwin look all           # a picture of every camera plugged in, its serial number on it: which one is which?
./edwin seat 1 --camera    # the camera on arm 1 (--which 1234, the end of its number, if several are in); 'seat table --camera'
./edwin look 3             # arm 3's camera, one picture (or 'look table')
./edwin cameras            # keeps the five on, and gives their pictures to games and other PCs
./edwin --seat 1 read      # one real arm, reading only
./edwin --seat 1 --go home # moves it
./edwin old <command>      # the same with Kinova's older API
./edwin update             # our latest code, the two environments, then doctor
./edwin test [old]         # the tests
```
`franka2/root_setup.sh` is the one thing that needs root there: names and fixed addresses for the arms' USB plugs, so that
four arms at the same address work and none becomes the PC's way to the internet; permissions for the SO-101s' boards.
`franka2/try_root.sh` and `try_rules.sh` try it without root and without touching the PC.

## Install elsewhere
Python 3.11 or 3.12, in an environment of its own: see `requirements.txt`. Kinova's API is `kortex_api` 2.9.1.dev1, which
isn't public and isn't in this repo: `requirements.txt` has its fingerprint. The code also runs with the public 2.3.0. Both
work with firmware 2.3.x and 2.1.x: with another one the code reads the arm and refuses to move it.

- **2.1.x** doesn't know waypoint lists. It gets the whole path instead, a row per millisecond, as Kinova's own ROS driver
  did then (tried on a stand-in only).
- **An arm resting folded past a joint limit,** as it does once switched off, takes no path that starts there. It's given
  the end pose only, one joint at a time, and stopped if it goes too fast: `joint 3 -22` first (done on a real arm).

## Use
```
python -m edwin_real read                         # without --seat or --ip: a stand-in arm
python -m edwin_real --ip 192.168.1.10 read       # a PC with one arm (this is its address by USB)
python -m edwin_real --seat 1 read                # Linux, several arms: the one of seat 1
python -m edwin_real --seat 1 home                # checks, says what it would do, sends nothing
python -m edwin_real --seat 1 --go home           # moves
```
In the order they are used at an arm: `read`, `joint 6 5`, `home`, `grip open`, `grip close`, `zone on`, `over`, `mark 1` to
`mark 4`, `zone off`, `hover C2`, `move --height 150 --empty`, `move --empty`, `move`. Also `stop` (from another
terminal), `clear`, `retract`, `home --table`, `replay <file>`. `python -m edwin_real <command> --help` for each.

The arm's login is never in this repo: `EDWIN_ARM_LOGIN` (`user:password`), or `login.txt` in the home folder, or typed.
The home folder (`EDWIN_REAL_HOME`, else `~/edwin-real`) also keeps the seats, each arm's place, the logs and the last move.

## A whole game
```
python -m edwin_game.run --config edwin_game/configs/gen3_tictactoe_scripted.yaml --games 1 --backend real
```
plays it on four stand-in arms. `--real-arms --go` instead: on the four real ones, only with somebody next to them; without
`--go` it refuses. One arm moves at a time. Before each move the three others are read: home, still, fingers closed, no
fault, or nobody moves. No camera checks the board yet: where a cube is, is what the arm says it did. Cubes only, no discs.

With `edwin_game/configs/play_tictactoe_seer.yaml --conditions own` instead, each agent decides from its own arm's picture:
the arm goes to its look pose, stops, its camera takes a picture whose light came after the stop, it goes home. On stand-in
arms the cameras are pretend ones, which draw the cubes as seen from where the arm's hand really is. On real arms, each one
first does that board's look pose by itself with somebody watching the camera's cable: `--seat 1 --camera --go pose
tictactoe`, then `pose tictactoe --cable-ok`. `--film` films the game; `--cameras` keeps the cameras on in a game played in words.

### Three arms, four players
```
python -m edwin_game.run --config edwin_game/configs/three_tictactoe_seer.yaml --games 1 --backend real
```
Players 2 and 4 share the table's arm 2: it turns to its right for one's picture, to its left for the other's
(`edwin_sim/three_arms.json`). The game needs these three arms and their cameras plus the wide one, no more.
- **Which real arm is which: `seats`,** in the config's `settings` or `--seats 4,2,3` (the default): the table's arm 1 is real arm 4, its
  shared arm 2 real arm 2, its arm 3 real arm 3. The shared arm stands on the left of the table's arm 1. If it stands on its right, it's
  `--seats 3,2,4`.
- Messages, logs, cameras and places keep the real arms' own numbers; in the game's log `arm` is the player and `real_arm` the arm.
- **The start checks the seats against the marks.** The sheet may lie turned by quarters. An arm more than 5 cm or 8 degrees from its place,
  or seats that are the mirror image: refused, and it says which seats fit.
- The shared arm's camera cable is watched at both its looks: `--seat 2 --camera --go pose tictactoe --turned right`, then
  `--turned left`, each noted with `--cable-ok`.

## The cameras
```python
from edwin_real.cameras import Cameras, Remote

with Cameras() as cams:            # Cameras(pretend=True): five pretend ones
    shot = cams.take(3)            # shot.rgb: arm 3's picture, its light gathered after this call
Remote().take("table")             # the same from another program, while `edwin cameras` runs
```
- Read as plain webcams (V4L2), colour only: 1280 x 720 at 15 frames/s for the four, 1920 x 1080 for the wide one. Each has a
  program of its own, they open one after the other, and one that is silent for a second is started again, alone.
- The same exposure, gain and white balance held on the four (`edwin light` finds them once, on the lit table).
- `edwin cameras --one`: only one on at a time, about 1.1 s a picture, for when the cables can't carry them together.
- `edwin cameras --test 60`: they all film for an hour; it counts what's missing.
- **At most one camera on a slow (480 Mb/s) link per hub:** two of them freeze each other. `doctor` says which part to change.
- It answers this PC only. From another one: `ssh -L 8791:127.0.0.1:8791 <the cameras' PC>`.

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
`draw.py` a move in pictures · `game.py` a game on four arms, or three · `tables.py` which real arm is which on a table of three · `usb.py` one plug per arm · `seats.py` who sits where ·
`doctor.py`, `boards.py`, `camfind.py` what's plugged in · `cameras.py`, `webcam.py`, `pretendcam.py` the cameras · `look.py` an
arm looks · `camlook.py`, `camtest.py` one picture, the hour's test · `franka2/` that PC's set-up · `tests/` (`python -m pytest edwin_real/tests`, about 8 minutes, no arm).

## Not known until a real arm says
- How far it goes on after a normal stop: Kinova's release notes say "significantly far". `joint 1 20 --stop-after 1` measures
  it, with `--quick` for the emergency stop.
- That it holds its pose after an emergency stop from here or from the pad's RB, and that it stops by itself when the
  cable comes out.
- By USB on Linux: the first real arm came up as planned (driver `rndis_host`, its plug named, its address answers). Not known:
  how four behave together, and that Kinova's 2.9.1 gets along with a Gen3 lite.
- What the camera's cable does at the look poses: they bend joint 5 to 117-135 degrees.
- The gripper: its widths come from the meshes, and Kinova gives no force.
- How well it follows a path, and where its fingertips really are: the model's arm is perfect, a real one isn't.

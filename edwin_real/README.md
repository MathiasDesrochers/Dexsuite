# edwin_real: real Kinova Gen3 lite, one or four

The LLM asks for one thing, `do_move(arm, piece, place)`. This package does it on real arms, with the sim's own planner
and the sim's names. Everything also runs on stand-in arms, local servers that speak Kinova's protocol. It also runs the
table's five cameras: one on each arm's hand, a wide one over the table.

**On real arms since 29 Dec 2026.** Three of them, around one table, play the game's whole moves in the air: 15 cm over the
table, without a block, 35 to 41 s each at `--speed 4`. Not yet on real arms: the marks, a block, a game, a look with the camera
on. What only a real arm can tell is listed at the end.

## On franka2, the robots' PC
Everything is in `~/edwin-coord/`, and `edwin` stands for `python -m edwin_real`:
```
cd ~/edwin-coord
./edwin doctor             # what's plugged in, which one is which, is it well. Reads, never moves
./edwin seat 1             # the arm just plugged in gets seat 1, by its serial number (--so101 for an SO-101)
./edwin look all           # a picture of every camera plugged in, its serial number on it: which one is which?
./edwin seat 1 --camera    # the camera on arm 1 (--which 1234, the end of its number, if several are in); 'seat table --camera'
./edwin look 3             # arm 3's camera, one picture (or 'look table')
./edwin cameras            # keeps on those that have a seat, and gives their pictures to games and other PCs
./edwin --seat 1 read      # one real arm, reading only
./edwin --seat 1 --go home --table     # to where the arms of a game wait. 'grip close' first: open fingers don't fit there
./edwin --seat 1 --go retract          # folds it: the pose to switch it off from, it has no brakes
./edwin --seat 1 --go holder           # turns its hand so that the side its camera goes on faces up
./edwin --seat 1 --go touch            # where it stands: it goes over the sheet's four marks, the keyboard's arrows do the rest
./edwin --go match         # which camera is on which arm? Each hand opens its fingers in turn, and the cameras get their seats
./edwin play --config edwin_game/configs/three_tictactoe_scripted.yaml --conditions shared --games 1       # a game, on pretend arms
./edwin play ... --real-arms --go      # the same on the real ones ("A whole game" below)
./edwin pages              # each arm's own web page at its own address: they all have the same one by USB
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
  did then (one small move on a real arm; the others were updated to 2.3.4 since).
- **An arm resting folded past a joint limit,** as it does once switched off, takes no path that starts there. It's given
  the end pose only, one joint at a time, and stopped if it goes too fast. `home`, `retract`, `joints` and `holder` do that first
  by themselves; by hand it's `joint 3 -22`.

## Use
```
python -m edwin_real read                         # without --seat or --ip: a stand-in arm
python -m edwin_real --ip 192.168.1.10 read       # a PC with one arm (this is its address by USB)
python -m edwin_real --seat 1 read                # Linux, several arms: the one of seat 1
python -m edwin_real --seat 1 home                # checks, says what it would do, sends nothing
python -m edwin_real --seat 1 --go home           # moves
```
In the order they are used at an arm: `read`, `joint 6 5`, `home`, `grip open`, `grip close`, `touch`, `hover C2`,
`move --height 150 --empty`, `move --empty`, `move`. With the Xbox pad instead of `touch`: `zone on`, `over`, `mark 1` to `mark 4`,
`zone off`. Also `stop` (from another terminal), `clear`, `retract`, `home --table`, `joints x 20 90 x x x` (six angles, x stays),
`holder`, `replay <file>`.
`python -m edwin_real <command> --help` for each.

**Several arms around one table:** before one moves, the others are read, and its path is refused if it comes within
2.5 cm of where one of them is once both have done their marks, 6 to 10 cm before that; an arm that doesn't answer is taken where
it was last seen, and kept 10 cm away from. For that it must know where they stand: by
their marks, or before those by `table.json` in the home folder, `{"arms": {"1": [x mm, y mm, facing deg], ...}}`, the
sheet's middle at 0, 0 and its axes. Without either, an arm is tried at every place the sim has. **Whoever moves an arm changes that
file:** marks more than 10 cm or 15 degrees from what it says are from before the arm was moved, and don't count any more. An arm that file leaves out, and that doesn't answer, was taken off
the table: it doesn't count.
**In this order, at a new table:** `table.json`; every arm `grip close`, then `home --table` (folded, an arm hangs over the sheet);
the marks of each one, **before the cameras go on**: with a camera on the hand and 10 cm to keep, some marks can't be reached.
`--alone` leaves the check out. The camera counts only as designed (`edwin_sim/gen3lite_camera.json`): one put on the other side
of the hand isn't seen, and the wrist crushes it when it folds.

The arm's login is never in this repo: `EDWIN_ARM_LOGIN` (`user:password`), or `login.txt` in the home folder, or typed.
The home folder (`EDWIN_REAL_HOME`, else `~/edwin-real`) also keeps the seats, each arm's place, the logs and the last move.

## A whole game
```
python -m edwin_game.run --config edwin_game/configs/gen3_tictactoe_scripted.yaml --games 1 --backend real
```
plays it on four stand-in arms. `--real-arms --go` instead: on the four real ones, only with somebody next to them; without
`--go` it refuses. `--arm-speed 4`: four times the slow speed they start with. One arm moves at a time. Before each move the three others are read: home, still, fingers closed, no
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
(`edwin_sim/three_arms.json`). The game needs these three arms and their cameras plus the wide one, no more. With no camera
at the seat `table` it plays without the wide one, whose picture is only for people.
- **Which real arm is which: `seats`,** in the config's `settings` or `--seats 4,2,3` (the default): the table's arm 1 is real arm 4, its
  shared arm 2 real arm 2, its arm 3 real arm 3. The shared arm stands on the left of the table's arm 1. If it stands on its right, it's
  `--seats 3,2,4`.
- Messages, logs, cameras and places keep the real arms' own numbers; in the game's log `arm` is the player and `real_arm` the arm.
- **The start checks the seats against the marks.** The sheet may lie turned by quarters. An arm more than 5 cm or 8 degrees from its place,
  or seats that are the mirror image: refused, and it says which seats fit.
- The shared arm's camera cable is watched at both its looks: `--seat 2 --camera --go pose tictactoe --turned right`, then
  `--turned left`, each noted with `--cable-ok`.

### The table as it was built: a square, and arm 1 only looks
```
python -m edwin_game.run --config edwin_game/configs/square_eye_tictactoe_seer.yaml --games 1 --backend real
```
Four arms at the corners of a square of 64 cm, the board at 45 degrees (`table: square`, `edwin_sim/three_arms_square.json`). Real arm 1 is broken: its
power stays off, it is never moved by this code. With `table: square_eye` it stands up at its corner and **only looks**: player 4 decides from arm 1's
camera, arm 4 moves its cube. The log, the film and `summary.md` say so; the players aren't told. With `table: square` arm 4 turns to look for both players
instead, and arm 1 stays folded.
- **Place arm 1 first, with the board and its lines on the table and nothing on its cells:** `./edwin arm1 tictactoe`, then http://localhost:8792: its live
  picture, a green outline the board must fill, and which joint to turn which way. Once it fits and holds still it's kept: where the camera is, from the
  board's printed lines, so the arm's six joints. The other arms keep 10 cm away from there. `--fingers open` if its fingers are.
- **Then arm 1 is watched:** before every move and every look of another arm, in a game or by a command, its camera takes a picture. If the board isn't where
  it was, by 2 or 3 mm, nobody moves until arm 1 is placed again. `./edwin arm1 off` stops that, for when the marks' sheet covers the board.
- If it doesn't hold: fold it back as it was, `./edwin arm1 folded`, and play with `table: square`.
- Another board, or arm 1 touched: `./edwin arm1 <board>` again. In `pose <board>`, arm 4 then has one look, without `--turned`.
- Its camera gives 1920 x 1080 at 6 pictures a second, or the others' 1280 x 720 if it can't. What the player gets is cut around the board.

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
- Slow: 10 deg/s per joint and 50 mm/s at the hand; `--speed` up to 4 times that, or what the arm accepts in a path if that's
  less: 29 deg/s for joints 1 to 3 and 21 deg/s2 for the elbow (`model.PATH_SPEED`, `PATH_ACCEL`: asked on three arms, lower than
  Kinova's tables). It speeds up and slows down gently: the arm refuses a sudden change long before those.
- Before a path is sent: it starts where the arm is; no jump; 3 deg inside every joint limit; nothing but the base closer
  than 50 mm to the table; the arm doesn't hit itself, nor another arm; speeds and accelerations. Then the arm's own check of
  it. During a `move`, and only once the four marks have said where the table is, the 50 mm become 5.
- If the straight way to a pose doesn't pass, it goes by a pose between, found by trying (`way.py`).
- While it moves, 20 times a second: a fault, off its path, too low: stopped.
- Ctrl+C, an error, a crash: the arm is stopped and the session closed. The program killed or the cable out: the arm is
  told, when we connect, to stop by itself after 1 s without news.
- It never clears a fault by itself, and it puts back every setting it changes.

Kinova's protection zones only work when the arm is driven in straight lines (the Xbox pad, the web page), not in the
joint paths used here. `zone on` is for the pad; for our own paths `guards.py` checks the table.

## Where the arm is
`python -m edwin_real.sheet <folder>` writes the marks sheet (Letter and A4), to print at 100 %. It lies once, in the middle, for
all the arms. The closed fingertips touch its four marks; three give the base's place and turn, the fourth checks them (4 mm).
- **`touch`** goes over each mark by itself; the arrow keys bring the fingertips onto it, `T` lets them down until they feel the
  paper, Enter says they're there. From another PC: `ssh -t franka2 'cd edwin-coord && ./edwin --seat 1 --go touch'`. Tried on
  pretend arms only.
- With the Xbox pad: `over`, then `mark 1` to `mark 4`.

`python -m edwin_real.place` says how good that is with 1 mm of noise on every reading.

## Files
`driver.py` the arm · `guards.py` what a path must pass · `others.py` the arms beside it · `way.py` a pose between · `paths.py`
joint-path files and their timing · `model.py`, `shape.py`, `body.py` the arm on paper · `pages.py` the arms' web pages · `place.py`, `sheet.py`, `touch.py` the marks · `move.py` the move · `standin.py` the stand-in ·
`draw.py` a move in pictures · `game.py` a game on four arms, or three · `tables.py` which real arm is which on a table of three · `usb.py` one plug per arm · `seats.py` who sits where ·
`doctor.py`, `boards.py`, `camfind.py` what's plugged in · `cameras.py`, `webcam.py`, `pretendcam.py` the cameras · `look.py` an
arm looks · `eye.py`, `boardfind.py` arm 1 that only looks: where it stands, from the printed board · `camlook.py`, `camtest.py` one picture, the hour's test · `whose.py` which camera is on which arm · `franka2/` that PC's set-up · `tests/` (`python -m pytest edwin_real/tests`, about 8 minutes, no arm).

## Not known until a real arm says
Known since 30 Dec 2026, from three arms: a normal stop at 10 deg/s takes 0.15 s and half a degree; they stay within 0.8 deg of
their path and end within 0.23 deg; four by USB get along on one PC, and so does Kinova's 2.9.1. Not known:
- How far one goes on after a normal stop at `--speed 4`. `joint 1 20 --stop-after 1` measures it, with `--quick` for the
  emergency stop.
- That it holds its pose after an emergency stop from here or from the pad's RB, and that it stops by itself when the
  cable comes out.
- What the camera's cable does at the look poses: they bend joint 5 to 117-135 degrees.
- The gripper: its widths come from the meshes, and Kinova gives no force.
- Where its fingertips really are: the model's arm is perfect, a real one isn't.

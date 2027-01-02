# edwin_real: the real Kinova Gen3 lite around the printed grid

The games of [`fourarms`](../fourarms) ask for four things: put a cube in a pocket, move one, take a picture, put everything back. This package does
them on the real arms. Arms 2, 3 and 4 move, one at a time; arm 1 has a broken wrist: its power stays off, no code ever moves it, arms 2 and 3 move
its cubes, and the camera on its hand watches the board. `fourarms/plan.py` works each move out, and `guards.py`, which shares no code with it,
checks it before the arm gets it.

Everything also runs without any arm: on stand-ins, local servers that speak Kinova's protocol, with pretend cubes and drawn pictures.

**On real arms so far:** three of them, in the air over an older table (29 and 30 Dec 2026), then where they wait and through a whole pick and place, by a
script, one cube carried there and back (1 Jan 2027). Not yet: the marks, this grid, a game. What only a real arm can tell is listed at the end.

## On franka2, the robots' PC
Everything is in `~/edwin-coord/`, and `edwin` stands for `python -m edwin_real`. In the order it's used at the arms. Folded, they hang over the
sheet: all three go up to where they wait before one of them touches it. Arm 4 first, then 2, then 3, each time:
```
cd ~/edwin-coord
./edwin update edwin/real-grid                        # the code of that branch, then doctor. Without a name: the usual branch
./edwin doctor                                        # what's plugged in, which one is which, is it well. Reads, never moves

./edwin --seat 4 --camera --go pose                   # slowly up to where it waits, over the bare sheet, its fingers open. Look at its camera's cable
./edwin --seat 4 pose --cable-ok                      # on the way ... it was fine: noted. The same for 2 and 3. From then on it's "home"

./edwin --seat 4 --camera --go --speed 3 touch        # no grid yet: it goes over its four points, the arrow keys do the rest, and it goes back
./edwin --seat 4 --camera --go --speed 3 hover B3     # is the place right? The fingertips 6 cm over B3
./edwin --seat 4 --camera --go --speed 3 home         # back to where it waits, before the next arm does these three

./edwin --seat 4 --camera --go --speed 3 cube --empty # the small test piece in its outline on the sheet: there and back without a cube
./edwin --seat 4 --camera --go --speed 3 cube --times 5      # an orange or blue cube in B3: five times there and back, a picture after each drop

./edwin arm1                                          # the big grid on, arm 1 stood up by hand: http://localhost:8792 says what to turn
./edwin light                                         # once, with the lamps as they'll stay: one light setting for all the cameras, kept
./edwin play connect5 --team colours --go             # 20 cubes home: a game. The same line without --go: on pretend arms
./edwin play meeting --team follower --games 2 --go   # four signs in the corners, nine lids in

./edwin --seat 4 --camera --go --speed 3 retract      # folded: before its power goes off, it has no brakes
```
Also: `seat 1` (the arm just plugged in gets seat 1), `seat 1 --camera`, `look all`, `look 3`, `cameras`, `match`, `pages`, `panel` (the root README's;
with `--go`, the real arms), `read`, `stop` (from another terminal: every arm), `clear`, `aside` (behind its base: room for your hands over the table;
`home` brings it back), `holder`, `joint 6 5`, `joints x 20 90 x x x`, `mark`, `over` and `zone` (for the Xbox pad). `./edwin old <command>` is the same
with Kinova's older API, `./edwin test [old]` runs the tests. `--help` after any of them.

`franka2/root_setup.sh` is the one thing that needs root there: names and fixed addresses for the arms' USB plugs, so that
four arms at the same address work and none becomes the PC's way to the internet.
`franka2/try_root.sh` and `try_rules.sh` try it without root and without touching the PC.

**Where the arms wait:** over the board, where their own cameras see all of it, their fingers open. A move starts and ends there, and a picture needs no
move. Two hands are 20 cm apart there: more than the 10 cm asked for before the marks are done, so two arms wait there while the third touches its own. If
the power goes off they sink, slowly, onto what's under them: `retract` first.

## Install elsewhere
Python 3.11 or 3.12, in an environment of its own: see `requirements.txt`. Kinova's API is `kortex_api` 2.9.1.dev1, which
isn't public and isn't in this repo: `requirements.txt` has its fingerprint. The code also runs with the public 2.3.0. Both
work with firmware 2.3.x and 2.1.x: with another one the code reads the arm and refuses to move it.

- **2.1.x** doesn't know waypoint lists. It gets the whole path instead, a row per millisecond, as Kinova's own ROS driver
  did then (one small move on a real arm; the others were updated to 2.3.4 since).
- **An arm resting folded past a joint limit,** as it does once switched off, takes no path that starts there. It's given
  the end pose only, one joint at a time, and stopped if it goes too fast. `pose`, `home`, `touch`, `aside`, `retract`, `joints` and `holder` do
  that first by themselves; by hand it's `joint 3 -22`.

## One arm
```
python -m edwin_real read                         # without --seat or --ip: a stand-in arm
python -m edwin_real --ip 192.168.1.10 read       # a PC with one arm (this is its address by USB)
python -m edwin_real --seat 4 read                # Linux, several arms: the one of seat 4
python -m edwin_real --seat 4 --camera home       # checks, says what it would do, sends nothing
python -m edwin_real --seat 4 --camera --go home  # moves
```
**Several arms around one table:** before one moves, the others are read, and its path is refused if it comes within 2.5 cm of one of them once both have
done their marks, 10 cm before that. An arm that doesn't answer is taken where it was last seen, and kept 10 cm away from: arm 1 is one of those. Where they
stand: as their marks say, else where the board has them, else as `table.json` in the home folder says: `{"table": "grid", "arms": {"1": [x mm, y mm,
facing deg], ...}}`, the sheet's middle at 0, 0. Marks more than 10 cm or 15 degrees from what it says are from before the arm was moved, and don't count
any more. An arm that file leaves out, and that doesn't answer, was taken off the table. `--alone` leaves the check out.

The camera counts only as designed (`fourarms/arm/camera.json`): one put on the other side of the hand isn't seen, and the wrist crushes it when it folds.

The arm's login is never in this repo: `EDWIN_ARM_LOGIN` (`user:password`), or `login.txt` in the home folder, or typed.
The home folder (`EDWIN_REAL_HOME`, else `~/edwin-real`) also keeps the seats, each arm's place, arm 1's, the logs, the pictures and the games.

## Where an arm stands
`python -m edwin_real.sheet <folder>` writes the paper that lies under the grid: nine letter pages to tape together, 1:1 (print at 100 %), and the four
signs of Meeting point. A grey square under every pocket, the grid's outline, the test piece's, and eight points: each arm touches the four that are near
it with its closed fingertips. Three give its base's place and turn, the last one checks them (4 mm).
- **`touch`** goes over each point by itself; the arrow keys bring the fingertips onto it, `T` lets them down until they feel the paper, Enter says they're
  there. From another PC: `ssh -t franka2 'cd edwin-coord && ./edwin --seat 4 --camera --go touch'`. The grid isn't on the sheet yet.
- With the Xbox pad: `over`, then `mark` and a point's number.
- `python -m edwin_real.place`: how good that is with 1 mm of noise on every reading. About 2 mm on the worst pocket; a pocket straightens a cube let go 4 mm off.

## The first cube: `cube`
On the small test piece, which has two pockets and goes where the sheet shows it, at B3 and C3. The cube goes from one to the other and back, let go 5 mm
over the table. After each drop the arm's own camera takes a picture from 25 cm: does the pocket alone straighten it? By the cube's colour the same picture
says if it came along: still in its old pocket, it's tried once more, in neither, it stops. Nothing of it without the marks.

## Arm 1 only looks: `arm1`
Somebody stands it up by hand, its power off, its fingers closed. Its camera looks at the board from straight over its own side. Its holder isn't the others':
theirs leans the camera 18 degrees toward the fingers, which would fill half of its picture. Arm 1 never holds anything, so its front half is the one that
doesn't lean (`arm/holder/collar_front_straight.obj`; the lens is at the same place).
The page shows its live picture, the green outline the grid must fill, and which joint to
turn which way. Once it fits and holds still it's kept: where the camera is, from the printed grid itself, so how the arm stands, to about
2 cm (its base is only known to a centimetre). If that isn't known to 5 cm, it isn't kept. With or without Meeting point's lids. The others keep 10 cm away.
- **Then it's watched:** before every move of another arm, in a game or by a command. If the board isn't where it was in its picture, by 2 or 3 mm,
  nobody moves until it's placed again. `./edwin arm1 off` stops that.
- It won't hold: the same camera on any stand on that side, `./edwin arm1 place --stand`. The last thing to try: from another place than the other three's it
  shows another side of each cube, and the page says how far off it is. Put arm 1 back as it was left, then say so: `./edwin arm1 left`.
- Its zoom is read from the camera itself once, if Intel's `rs-enumerate-devices` is there. Without it the book's number is used: a few mm less sure.

## A game: `play`
`./edwin play connect5` or `meeting`, with the choices of `python -m fourarms play --help` (who plays, how many games, what they see). Without `--go`:
pretend arms and cameras, the same code.
- **Before the first game** the cameras of arms 2, 3 and 4 and arm 1's each look: the 20 cubes have to be home and the cells empty, or it says which pocket is
  wrong.
- **A move:** arm 1's picture is checked, the way is worked out whole, checked by the guards, then played: to the cube, to the pocket, back. No tap on the
  cube after the drop, and the hand doesn't spin: of the ways to hold a cube it takes the one nearest to how it waits. Only arm 2, at arm 1's
  pockets 1-1 and 1-2, turns its wrist a quarter turn: else its camera would come within 10 cm of arm 1.
- **Did the cube come along?** Pretend fingers feel it. Real ones read the same around a cube as around nothing, so a photo has to say it: `cube` goes by
  its own picture, `play` by one after each move (from the branch `edwin/first-turn` on). If it's back in its pocket it's tried once more; anything else
  stops the game and says which cube is where.
- **A player's picture** is its own arm's, from where it waits, made into the one the same camera would take for each of the four, from its own side
  (`fourarms/camera.py`): the same pocket at the same pixels, as white in the same light, 648 x 580, no finger and no wood in it. The camera's own photo stays
  beside it in the log, and P on the screen shows it. If it shows a cube elsewhere than the game has it, the game stops (`--trust`: says so and goes on).
- **After a game** every cube is put back, they look again, and the next game starts by itself, up to `--games`.
- `--no-pictures`: nobody looks, arm 1's camera isn't needed, and somebody vouches that the 20 cubes are home.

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
- **At most one camera on a slow (480 Mb/s) link per hub:** two of them freeze each other. `doctor` says which part to change. `light`
  works all the same: only one is on at a time then, which takes about 3 minutes.
- It answers this PC only. From another one: `ssh -L 8791:127.0.0.1:8791 <the cameras' PC>`.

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
- `./edwin stop` in another terminal: every arm that answers is stopped, or the one of `--seat`, and the programs that were moving one end. Between two
  moves it counts too: nothing more is sent. It says for each arm that it stands still, or that it doesn't answer.
- Ctrl+C, an error, a crash: the arm is stopped and the session closed. The program killed or the cable out: the arm is
  told, when we connect, to stop by itself after 1 s without news.
- It never clears a fault by itself, and it puts back every setting it changes.

Kinova's protection zones only work when the arm is driven in straight lines (the Xbox pad, the web page), not in the
joint paths used here. `zone on` is for the pad; for our own paths `guards.py` checks the table.

## Files
`table.py` the table behind the games' calls · `move.py` where an arm waits, and one move, leg by leg · `cube.py` the first cube · `look.py` an arm looks · `eye.py` arm 1's camera · `boardfind.py`,
`fingers.py` the grid in a picture, and what the hand covers of it · `driver.py` the arm · `halt.py` a stop from another terminal · `guards.py` what a path must pass · `others.py` the arms beside it ·
`way.py` a pose between · `paths.py` joint paths and their timing · `model.py`, `shape.py`, `body.py` the arm on paper · `sheet.py`, `grid.json` the paper under the
grid · `place.py`, `touch.py` where an arm stands · `cameras.py`, `webcam.py`, `camfind.py`, `camlook.py`, `camtest.py` the cameras · `whose.py` which camera is on which
arm · `doctor.py`, `usb.py`, `seats.py`, `pages.py` what's plugged in, who sits where · `standin.py`, `pretend.py`, `pretendcam.py` pretend arms, cubes and
pictures · `franka2/` that PC's set-up · `tests/` (`python -m pytest edwin_real/tests`, no arm; `EDWIN_LONG=1` adds whole games).

## Not known until a real arm says
Known since 30 Dec 2026, from three arms: a normal stop at 10 deg/s takes 0.15 s and half a degree; they stay within 0.8 deg of
their path and end within 0.23 deg; four by USB get along on one PC, and so does Kinova's 2.9.1. Not known:
- How far one goes on after a normal stop at `--speed 4`. `joint 1 20 --stop-after 1` measures it, with `--quick` for the
  emergency stop.
- That it holds its pose after an emergency stop from here or from the pad's RB, and that it stops by itself when the
  cable comes out.
- What the camera's cable does over the board, and on the way of another arm: the cable isn't in any check. Tied along the arm, it stays off.
- Whether arm 1 stays as it's put, its power off, for a whole game. Its elbow carries the most there, 1.6 N m by the model.
- Whether the shadows of three arms over the board trouble the pictures. On drawn ones they don't, under one hard lamp.
- Whether the real pictures of the grid read as well as the drawn ones. Before `light`, the cameras see white as red: that's allowed for.
- **What the gripper says around a cube.** Its widths come from the meshes, and Kinova gives no force. Asked for 25 mm with a 35 mm cube between its
  fingers, a real one said 25 and held it (1 Jan 2027): that's why a photo says if a cube came along. To measure: what it says when it closes all the way,
  with a cube and without. If the two differ, the fingers can tell it too: `SQUEEZE` and `WIDTH_OFF` in `move.py`.
- Where its fingertips really are: the model's arm is perfect, a real one isn't.

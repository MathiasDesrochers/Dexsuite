# edwin_real.so101: a real SO-101

The same as `edwin_real/` does for a Gen3 lite: `do_move(arm, piece, place)` on a real arm, with the sim's planner and names,
the same guards, and a stand-in arm to run everything without one. **Nothing here has moved a real arm yet.**

An SO-101 falls when its motors are off. So a stop, an error, Ctrl+C, a killed program or a pulled USB cable all leave the
motors holding. Only `off` lets go, and only folded (`rest`) or `--held`. Without power nothing holds.

## Install
`edwin_real/requirements.txt`, then `requirements.txt` here: `pyserial` and Feetech's small library (pure Python, the one
LeRobot itself uses). Not LeRobot: it needs PyTorch. What is used of it is its calibration: same registers, same file, so an
arm calibrated here is calibrated for LeRobot too, and the other way round.

On franka2: `~/edwin-coord/so101 <command>` (`franka2.sh`); `so101 update` takes the latest code.

## Use
```
python -m edwin_real.so101 look                  # what's plugged in; reads only
python -m edwin_real.so101 read                  # without --seat: a stand-in arm
python -m edwin_real.so101 --seat 1 read         # the real arm of seat 1
python -m edwin_real.so101 --seat 1 home         # checks, says what it would do, sends nothing
python -m edwin_real.so101 --seat 1 --go home    # moves
```
In the order they are used at an arm: `read`, `calibrate middle`, `calibrate travel` (only if it holds no calibration),
`angles`, `pose 1` to `3`, `on`, `joint wrist_roll 15`, `joint 1 20 --stop-after 1`, `home`, `grip open`, `grip close`, `rest`,
`off`, `mark 1` to `4`, `hover C2`, `move --height 60 --empty`, `move --empty`, `move`. `stopkey` in a second window: Enter
stops every arm.

From code:
```python
from edwin_real.so101 import guards
from edwin_real.so101.angles import Angles
from edwin_real.so101.driver import Arm
from edwin_real.so101.move import Block, RealTable

with Arm(port, Angles.load(1), guards.make(), go=True) as arm:
    RealTable({1: arm}, {1: place}, {"red1": Block("C2")}).do_move(1, "red1", "C4")
```

## What it holds to
- No `--go`, nothing sent. Reading writes nothing to the arm.
- Before a path goes: it starts where the arm is, no jump, 3 deg inside every limit (the model's and the motors' own), 30 mm
  over the table (3 during a `move`, once the marks have said where the table is), not into itself, not too stretched for its
  motors, not too fast. By default 15 deg/s and 50 mm/s.
- The arm isn't moved at all if: its angles were never checked in the three poses, it was calibrated again since, the supply is
  wrong for its motors, a motor is over 55 C, off, or complains.
- While it moves, 50 times a second: behind its path or pushing on something, too low, over 60 C, supply down, a motor off or
  silent, the stop file: it stops and holds.
- Switching on: each motor first gets the place it's at as its goal, then its strength little by little.
- Strength at most 70 % (gripper 35 %), and always under where a motor's own protection makes it go weak.
- Only `calibrate` writes something the motors keep, and what they held before is saved first (`calibrate back`).

## From the motors to the sim's angles
`angles.py`. LeRobot's calibration gives each joint's travel; its middle is the sim's zero. That is good to a few degrees, so
the marks (`place.py`) find the zeros of lift, elbow, wrist and roll together with the base's place. Three poses held by hand
catch a motor that turns the other way, a zero that is far off, two motors swapped.

One file per arm in the home folder (`EDWIN_REAL_HOME`, else `~/edwin-real`), `so101/arm<N>.json`; never in the repo.

## Files
`driver.py` the arm · `bus.py` its serial line · `angles.py` motors to angles · `guards.py` what a path must pass · `paths.py`
paths and their slowing down · `model.py` the arm on paper · `place.py`, `sheet.py` the marks · `move.py` the move ·
`draw.py` pictures · `look.py` what's plugged in · `standin.py` the stand-in · `tests/`.

## Not known until a real arm says
- How much play and bending it has: the numbers here are for 0.5 deg per joint (the model's own figure for its gears).
- How far it lags and sags with LeRobot's motor settings: `OFF_PATH`, `LIFT` and `PUSHING` in `driver.py` are guesses.
- How far it goes on after a stop; how hard 35 % of the gripper squeezes.
- That the motors' own protection behaves as their registers say.

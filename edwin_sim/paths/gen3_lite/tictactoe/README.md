# One whole scripted game, as joint paths

Tic-tac-toe 3x3 on the four Gen3 lite, 6 moves (blue wins), from `edwin_game/configs/gen3_tictactoe_scripted.yaml`, seed 0,
played in physics. One file per move, in the order played: `robot`, `arm`, `piece`, `to`, `joints`, `t_s`, `q_rad` (one row
per time, 10 ms apart), `grip` (0 open, 1 closed). Every move starts and ends at
home. Where the pieces, the cells and the bases are: `edwin_sim/layout_real_gen3_lite.json`.

- Each piece starts on its arm's supply slots, in order: X1 on `s1_1`, X2 on `s1_2`; O1 on `s2_1`, O2 on `s2_2`; X4 on `s3_1`;
  O4 on `s4_1`.
- Every joint stays inside Kinova's speeds and angles. **Accelerations go over the guide's for 0.1 to 0.2 s at a time on joints
  1 to 3: re-time the paths before sending them to a real arm** (`edwin_real/paths.py` does).
- To make others: run any game or move with `EDWIN_JOINT_PATHS=<folder>` set.

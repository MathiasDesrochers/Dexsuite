# Reach table: tictactoe4, the SO-101 with its camera

**Planned, not driven: the SO-101 with its D435i, a straight USB plug and the bracket on the gripper.** yes = the whole move there and back plans clear of the fixed scene; yes, not back = it can put a piece there but not pick it up again (no game does); yes (IK) = the approach and grasp poses only (another arm's slot); no = why not. Nothing here was run in physics.

| place | kind | arm 1 | arm 2 | arm 3 | arm 4 |
|---|---|---|---|---|---|
| A1 | cell | yes | yes, not back | no: s3_4 -> A1: carry: the arm would hit gripper - riser 2 at [-0.132, 0.098, 0.039] (and 62 other paths failed) | no: s4_6 -> A1: place: no release solves |
| A2 | cell | yes | yes, not back | yes | yes |
| A3 | cell | yes | no: s2_4 -> A3: carry: the arm would hit gripper - riser 1 at [-0.102, -0.137, 0.039] (and 62 other paths failed) | no: s3_1 -> A3: carry: the arm would hit gripper - riser 2 at [-0.161, 0.105, 0.039] (and 62 other paths failed) | yes |
| A4 | cell | yes, not back | no: s2_4 -> A4: carry: the arm would hit gripper - riser 1 at [-0.098, -0.132, 0.039] (and 62 other paths failed) | no: s3_6 -> A4: place: no release solves | yes |
| B1 | cell | yes | yes | no: s3_4 -> B1: carry: the arm would hit gripper - riser 2 at [-0.137, 0.102, 0.039] (and 62 other paths failed) | no: s4_1 -> B1: carry: the arm would hit gripper - riser 3 at [0.105, 0.161, 0.039] (and 62 other paths failed) |
| B2 | cell | yes | yes | yes | yes |
| B3 | cell | yes | yes | yes | yes |
| B4 | cell | yes, not back | yes | yes | yes |
| C1 | cell | yes | yes | yes, not back | yes |
| C2 | cell | yes | yes | yes | yes |
| C3 | cell | yes | yes | yes | yes |
| C4 | cell | no: s1_9 -> C4: carry: the arm would hit gripper - riser 4 at [0.137, -0.102, 0.039] (and 62 other paths failed) | no: s2_1 -> C4: carry: the arm would hit gripper - riser 1 at [-0.105, -0.161, 0.039] (and 62 other paths failed) | yes | yes |
| D1 | cell | no: s1_2 -> D1: place: no release solves | yes | yes, not back | no: s4_4 -> D1: carry: the arm would hit gripper - riser 3 at [0.098, 0.132, 0.039] (and 62 other paths failed) |
| D2 | cell | no: s1_2 -> D2: carry: the arm would hit gripper - riser 2 at [-0.153, -0.104, 0.039] (and 62 other paths failed) | yes | yes | no: s4_4 -> D2: carry: the arm would hit gripper - riser 3 at [0.102, 0.137, 0.039] (and 62 other paths failed) |
| D3 | cell | yes | yes | yes | yes, not back |
| D4 | cell | no: s1_9 -> D4: carry: the arm would hit gripper - riser 4 at [0.132, -0.098, 0.039] (and 62 other paths failed) | no: s2_6 -> D4: place: no release solves | yes | yes, not back |
| s1_1 | slot | yes | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) |
| s1_2 | slot | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) |
| s1_3 | slot | yes | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) |
| s1_4 | slot | yes | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) |
| s1_5 | slot | yes | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) |
| s1_6 | slot | yes | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) |
| s1_7 | slot | yes | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) |
| s1_8 | slot | yes | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) |
| s1_9 | slot | yes | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) |
| s2_1 | slot | yes (IK) | yes | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) |
| s2_2 | slot | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) |
| s2_3 | slot | yes (IK) | yes | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) |
| s2_4 | slot | yes (IK) | yes | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) |
| s2_5 | slot | no: no top-down IK (37.0 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) |
| s2_6 | slot | no: no top-down IK (41.3 cm from the pan axis) | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) |
| s2_7 | slot | no: no top-down IK (43.0 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) |
| s2_8 | slot | no: no top-down IK (32.9 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) |
| s2_9 | slot | no: no top-down IK (45.0 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) |
| s3_1 | slot | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (37.0 cm from the pan axis) |
| s3_2 | slot | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes | no: no top-down IK (41.3 cm from the pan axis) |
| s3_3 | slot | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (43.0 cm from the pan axis) |
| s3_4 | slot | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (38.9 cm from the pan axis) |
| s3_5 | slot | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) | yes | yes (IK) |
| s3_6 | slot | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) |
| s3_7 | slot | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) | yes | yes (IK) |
| s3_8 | slot | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) | yes | yes (IK) |
| s3_9 | slot | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) | yes | yes (IK) |
| s4_1 | slot | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) | yes |
| s4_2 | slot | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes |
| s4_3 | slot | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) | yes |
| s4_4 | slot | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) | yes |
| s4_5 | slot | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) | yes |
| s4_6 | slot | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) | yes |
| s4_7 | slot | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) | yes |
| s4_8 | slot | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) | yes |
| s4_9 | slot | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) | yes |

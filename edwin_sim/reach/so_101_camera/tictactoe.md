# Reach table: tictactoe, the SO-101 with its camera

**Planned, not driven: the SO-101 with its D435i, a straight USB plug and the bracket on the gripper.** yes = the whole move there and back plans clear of the fixed scene; yes, not back = it can put a piece there but not pick it up again (no game does); yes (IK) = the approach and grasp poses only (another arm's slot); no = why not. Nothing here was run in physics.

| place | kind | arm 1 | arm 2 | arm 3 | arm 4 |
|---|---|---|---|---|---|
| A1 | cell | yes | yes | yes, not back | yes |
| A2 | cell | yes | yes, not back | yes | yes |
| A3 | cell | yes | yes, not back | yes | yes |
| B1 | cell | yes | yes | yes, not back | yes |
| B2 | cell | yes | yes | yes | yes |
| B3 | cell | yes, not back | yes | yes | yes |
| C1 | cell | yes | yes | yes | yes, not back |
| C2 | cell | yes | yes | yes | yes, not back |
| C3 | cell | yes, not back | yes | yes | yes |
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

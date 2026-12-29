# Reach table: shape, the SO-101 with its camera

**Planned, not driven: the SO-101 with its D435i, a straight USB plug and the bracket on the gripper.** yes = the whole move there and back plans clear of the fixed scene; yes, not back = it can put a piece there but not pick it up again (no game does); yes (IK) = the approach and grasp poses only (another arm's slot); no = why not. Nothing here was run in physics.

| place | kind | arm 1 | arm 2 | arm 3 | arm 4 |
|---|---|---|---|---|---|
| A1 | spot | yes | yes, not back | no: s3_4 -> A1: carry: the arm would hit gripper - riser 2 at [-0.132, 0.098, 0.039] (and 62 other paths failed) | no: s4_6 -> A1: place: no release solves |
| A2 | spot | yes | yes, not back | yes | yes, not back |
| A3 | spot | yes | yes, not back | yes | no: s4_6 -> A3: place: no release solves |
| A4 | spot | yes | no: s2_4 -> A4: carry: the arm would hit gripper - riser 1 at [-0.1, -0.135, 0.039] (and 62 other paths failed) | no: s3_6 -> A4: carry: the arm would hit wrist_bracket - riser 4, wrist_d435i - riser 3, wrist_d435i - riser 4 at [0.166, 0.109, 0.039] (and 62 other paths failed) | yes |
| A5 | spot | yes, not back | no: s2_4 -> A5: carry: the arm would hit gripper - riser 1 at [-0.098, -0.132, 0.039] (and 62 other paths failed) | no: s3_6 -> A5: place: no release solves | yes |
| B1 | spot | yes | yes | no: s3_4 -> B1: carry: the arm would hit gripper - riser 2 at [-0.135, 0.1, 0.039] (and 62 other paths failed) | no: s4_6 -> B1: carry: the arm would hit wrist_bracket - riser 1, wrist_d435i - riser 1, wrist_d435i - riser 4 at [0.109, -0.166, 0.039] (and 62 other paths failed) |
| B2 | spot | yes | yes | yes, not back | yes |
| B3 | spot | yes | yes, not back | yes | yes |
| B4 | spot | yes | yes, not back | yes | yes |
| B5 | spot | yes, not back | yes | yes, not back | yes |
| C1 | spot | no: s1_2 -> C1: place: no release solves | yes | yes, not back | yes |
| C2 | spot | yes | yes | yes, not back | yes |
| C3 | spot | yes | yes | yes | yes |
| C4 | spot | yes, not back | yes | yes | yes |
| C5 | spot | yes, not back | yes | no: s3_6 -> C5: place: no release solves | yes |
| D1 | spot | yes, not back | yes | yes, not back | yes |
| D2 | spot | yes | yes | yes | yes, not back |
| D3 | spot | yes | yes | yes | yes, not back |
| D4 | spot | yes, not back | yes | yes | yes |
| D5 | spot | no: s1_9 -> D5: carry: the arm would hit gripper - riser 4 at [0.135, -0.1, 0.039] (and 62 other paths failed) | no: s2_6 -> D5: carry: the arm would hit wrist_bracket - riser 3, wrist_d435i - riser 2, wrist_d435i - riser 3 at [-0.109, 0.166, 0.039] (and 62 other paths failed) | yes | yes |
| E1 | spot | no: s1_2 -> E1: place: no release solves | yes | yes, not back | no: s4_4 -> E1: carry: the arm would hit gripper - riser 3 at [0.098, 0.132, 0.039] (and 62 other paths failed) |
| E2 | spot | no: s1_2 -> E2: carry: the arm would hit wrist_bracket - riser 2, wrist_d435i - riser 1, wrist_d435i - riser 2 at [-0.166, -0.109, 0.039] (and 62 other paths failed) | yes | yes | no: s4_4 -> E2: carry: the arm would hit gripper - riser 3 at [0.1, 0.135, 0.039] (and 62 other paths failed) |
| E3 | spot | yes | no: s2_6 -> E3: place: no release solves | yes | yes, not back |
| E4 | spot | yes | yes, not back | yes | yes, not back |
| E5 | spot | no: s1_9 -> E5: carry: the arm would hit gripper - riser 4 at [0.132, -0.098, 0.039] (and 62 other paths failed) | no: s2_6 -> E5: place: no release solves | yes | yes, not back |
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

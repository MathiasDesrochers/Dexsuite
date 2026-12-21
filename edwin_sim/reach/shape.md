# Reach table: shape

yes = IK at the approach and grasp poses AND a scripted pick-and-place there worked in sim; yes (IK) = IK only (another arm's slot, or a blocked spot); no = not reachable, with why.

| place | kind | arm 1 | arm 2 | arm 3 | arm 4 |
|---|---|---|---|---|---|
| A1 | spot | yes | yes | yes | yes |
| A2 | spot | yes | yes | yes | yes |
| A3 | spot | yes | yes | yes | no: there: carrying: the arm would hit wrist_d435i - arm 3 at [0.106, 0.19, 0.15] |
| A4 | spot | yes | yes | yes | yes |
| A5 | spot | yes | yes | yes | yes |
| B1 | spot | yes | yes | yes | yes |
| B2 | spot | yes | yes | yes | yes |
| B3 | spot | yes | yes | yes | yes |
| B4 | spot | yes | yes | yes | yes |
| B5 | spot | yes | yes | yes | yes |
| C1 | spot | no: there: carrying: IK failed at [-0.225, -0.229, 0.15] (pos err 0.2 mm, rot err 0.084 rad) | yes | yes | yes |
| C2 | spot | yes | yes | yes | yes |
| C3 | spot | yes | yes | yes | yes |
| C4 | spot | yes | yes | yes | yes |
| C5 | spot | yes | yes | no: there: carrying: the arm would hit wrist_d435i - arm 2 at [-0.19, 0.106, 0.15] | yes |
| D1 | spot | yes | yes | yes | yes |
| D2 | spot | yes | yes | yes | yes |
| D3 | spot | yes | yes | yes | yes |
| D4 | spot | yes | yes | yes | yes |
| D5 | spot | yes | yes | yes | yes |
| E1 | spot | yes | yes | yes | yes |
| E2 | spot | yes | yes | yes | yes |
| E3 | spot | yes | no: there: carrying: IK failed at [-0.126, 0.174, 0.15] (pos err 0.2 mm, rot err 0.047 rad) | yes | yes |
| E4 | spot | yes | yes | yes | yes |
| E5 | spot | yes | yes | yes | yes |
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

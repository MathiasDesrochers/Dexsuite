# Reach table: connect4

yes = IK at the approach and grasp poses AND a scripted pick-and-place there worked in sim; yes (IK) = IK only (another arm's slot, or a blocked spot); no = not reachable, with why.

| place | kind | arm 1 | arm 2 | arm 3 | arm 4 |
|---|---|---|---|---|---|
| c1 | column | yes | yes | no: no top-down IK (24.0 cm from the pan axis) | no: no top-down IK (24.0 cm from the pan axis) |
| c2 | column | yes | yes | no: no top-down IK (21.3 cm from the pan axis) | no: no top-down IK (21.3 cm from the pan axis) |
| c3 | column | yes | yes | yes | yes |
| c4 | column | yes | yes | yes | yes |
| c5 | column | yes | yes | yes | yes |
| c6 | column | no: no top-down IK (21.3 cm from the pan axis) | no: no top-down IK (21.3 cm from the pan axis) | yes | yes |
| c7 | column | no: no top-down IK (24.0 cm from the pan axis) | no: no top-down IK (24.0 cm from the pan axis) | yes | yes |
| s1_1 | slot | yes | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) |
| s1_2 | slot | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) |
| s1_3 | slot | yes | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) |
| s1_4 | slot | yes | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) |
| s1_5 | slot | yes | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) |
| s1_6 | slot | yes | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) |
| s1_7 | slot | yes | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) |
| s1_8 | slot | no: put into: carrying: IK failed at [-0.061, -0.149, 0.165] (pos err 10.7 mm, rot err 0.063 rad) | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) |
| s1_9 | slot | no: put into: carrying: IK failed at [-0.057, -0.163, 0.165] (pos err 22.2 mm, rot err 0.130 rad) | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) |
| s2_1 | slot | yes (IK) | yes | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) |
| s2_2 | slot | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) |
| s2_3 | slot | yes (IK) | yes | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) |
| s2_4 | slot | yes (IK) | yes | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) |
| s2_5 | slot | no: no top-down IK (37.0 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) |
| s2_6 | slot | no: no top-down IK (41.3 cm from the pan axis) | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) |
| s2_7 | slot | no: no top-down IK (43.0 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) |
| s2_8 | slot | no: no top-down IK (32.9 cm from the pan axis) | yes | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) |
| s2_9 | slot | no: no top-down IK (45.0 cm from the pan axis) | no: put into: carrying: IK failed at [-0.176, -0.055, 0.165] (pos err 22.4 mm, rot err 0.132 rad) | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) |
| s3_1 | slot | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (37.0 cm from the pan axis) |
| s3_2 | slot | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes | no: no top-down IK (41.3 cm from the pan axis) |
| s3_3 | slot | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (43.0 cm from the pan axis) |
| s3_4 | slot | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) | yes | no: no top-down IK (38.9 cm from the pan axis) |
| s3_5 | slot | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) | yes | yes (IK) |
| s3_6 | slot | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) | yes | no: behind the shoulder_pan's reach (114 deg, limit 110) |
| s3_7 | slot | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) | yes | yes (IK) |
| s3_8 | slot | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) | yes | yes (IK) |
| s3_9 | slot | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) | no: put into: carrying: IK failed at [-0.056, 0.176, 0.165] (pos err 21.6 mm, rot err 0.127 rad) | yes (IK) |
| s4_1 | slot | no: no top-down IK (37.0 cm from the pan axis) | no: no top-down IK (35.0 cm from the pan axis) | yes (IK) | yes |
| s4_2 | slot | no: no top-down IK (41.3 cm from the pan axis) | no: no top-down IK (37.5 cm from the pan axis) | no: behind the shoulder_pan's reach (114 deg, limit 110) | yes |
| s4_3 | slot | no: no top-down IK (43.0 cm from the pan axis) | no: no top-down IK (41.2 cm from the pan axis) | yes (IK) | yes |
| s4_4 | slot | no: no top-down IK (38.9 cm from the pan axis) | no: no top-down IK (38.9 cm from the pan axis) | yes (IK) | yes |
| s4_5 | slot | yes (IK) | no: no top-down IK (35.0 cm from the pan axis) | no: no top-down IK (37.0 cm from the pan axis) | yes |
| s4_6 | slot | no: behind the shoulder_pan's reach (114 deg, limit 110) | no: no top-down IK (37.5 cm from the pan axis) | no: no top-down IK (41.3 cm from the pan axis) | yes |
| s4_7 | slot | yes (IK) | no: no top-down IK (41.2 cm from the pan axis) | no: no top-down IK (43.0 cm from the pan axis) | yes |
| s4_8 | slot | yes (IK) | no: no top-down IK (32.9 cm from the pan axis) | no: no top-down IK (32.9 cm from the pan axis) | yes |
| s4_9 | slot | yes (IK) | no: no top-down IK (45.0 cm from the pan axis) | no: no top-down IK (45.0 cm from the pan axis) | no: put into: carrying: IK failed at [0.176, 0.055, 0.165] (pos err 22.4 mm, rot err 0.132 rad) |

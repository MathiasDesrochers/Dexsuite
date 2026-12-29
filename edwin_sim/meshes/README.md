# The camera and its holder, as they are drawn

Only what is **seen** in the pictures. What collides, what it weighs and where the lens is stay in
`edwin_sim/gen3lite_camera.json`. `edwin_sim/meshes/__init__.py` has the colours and puts these on an arm.

OBJ, in metres. Each flat or round face keeps its own corners, so the edges stay sharp.

| file | what it is | frame |
|---|---|---|
| `d435i_body.obj` | Intel RealSense D435i: the bar, 90 x 25 x 25 mm, half-round ends | the camera's |
| `d435i_glass.obj` | its dark front window | the camera's |
| `d435i_lenses.obj` | its four lenses, seen from the front, right to left: colour, left imager, projector, right imager | the camera's |
| `d435i_rings.obj` | a thin light ring around each lens, so the lenses show on the dark window | the camera's |
| `d435i_plug.obj` | a straight USB plug in its socket: 35 mm out, the worst case. No cable | the camera's |
| `collar_front.obj` | the Gen3 lite's printed collar, version 2: the front half, with the camera's plate | the gripper's |
| `collar_back.obj` | the back half | the gripper's |
| `collar_liner.obj` | the two soft liners | the gripper's |
| `collar_screws.obj` | the six M3 screws | the gripper's |
| `so101_d435i_bracket.stl` | the SO-101's printed bracket for the same camera, from its design's STEP (`edwin_sim/so101_camera.py`) | the SO-101's gripper body |

**The camera's frame:** origin at the middle of its back face. It looks along -z, y is the picture's top, x the
picture's right. The colour lens is at (-32.5, 0, -25.05) mm, the USB socket at the +x end: the end away from that lens.
These are the axes of a Genesis or OpenGL camera, so a camera pose `T` (4 x 4, at the lens) puts the mesh at
`T[:3, 3] - T[:3, :3] @ LENS`, turned by `T[:3, :3]`.

**The gripper's frame:** Kinova's `gripper_base_link`: origin at the last joint, z toward the fingertips, y along the
fingers' opening, x out of the broad side with the camera.

**Where they come from:** the collar from its design's STEP, assembled as it's worn; the words engraved under its plate
are left out. The camera is drawn from the sizes in Intel's datasheet (body, lens places, plug): a likeness, not
Intel's own model. Nothing here was measured on a real part.

# The arm's model

| what | where it comes from | licence |
|---|---|---|
| `gen3_lite.xml`, `meshes/*.stl` | Kinova's description of the Gen3 lite, as MJCF by MuJoCo Menagerie's recipe, with DexSuite's motors. Only the meshes' folder was renamed | `LICENSE-kinova` (BSD-3-Clause), `LICENSE-dexsuite` (MIT) |
| `camera.json` | where the RealSense D435i and its printed holder sit on the gripper, and their simple solid shapes | this package's |
| `holder/*.obj` | what is drawn of both, in metres. The holder is the printed part, in the gripper's frame. The camera is a likeness made from the sizes in Intel's datasheet, not Intel's model, in its own frame: origin at the middle of its back, looking along -z, y up in the picture | this package's |

Nothing here was measured on a real arm.

"""Does the arm hit itself in this pose? The hand, the fingers and the camera against the base, the arm and the forearm.

Kinova's controller doesn't check this in joint moves. Here MuJoCo does, on the solid shapes of this repo's Gen3 lite
(each mesh as its convex hull, so a little fatter than the real part), with the camera on the hand if there is one.
Kinematics only: nothing is simulated.
"""

from __future__ import annotations

import threading

import numpy as np

from edwin_real import model, shape

GAP = 0.005          # m: closer than this counts as touching

# Which group a body belongs to. Parts of one group never count against each other, nor against the next group along.
_GROUP = {"base_link": 0, "shoulder_link": 0, "arm_link": 1, "forearm_link": 2, "lower_wrist_link": 3,
          "upper_wrist_link": 4, "gripper_base_link": 5, "right_finger_prox_link": 5, "right_finger_dist_link": 5,
          "left_finger_prox_link": 5, "left_finger_dist_link": 5}
_NAME = {0: "the base", 1: "the upper arm", 2: "the forearm", 3: "the lower wrist", 4: "the upper wrist", 5: "the hand"}


class SelfCheck:
    def __init__(self, camera: bool = False, gap: float = GAP):
        import mujoco

        self.mj = mujoco
        spec = mujoco.MjSpec.from_file(shape.MODEL)
        for g in spec.geoms:
            if g.contype:
                g.margin = gap / 2
        if camera:
            hand = spec.body("gripper_base_link")
            for s in model.camera_solids():
                g = hand.add_geom()
                g.name = s["name"]
                g.pos = list(s["pos"])
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, np.asarray(s["R"], float).flatten())
                g.quat = list(q)
                if s["shape"] == "box":
                    g.type = mujoco.mjtGeom.mjGEOM_BOX
                    g.size = list(np.asarray(s["size"]) / 2)
                else:
                    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                    g.size = [s["size"][0], s["size"][1] / 2, 0]
                g.margin = gap / 2
                g.contype, g.conaffinity, g.group = 1, 1, 3
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self._one = threading.Lock()                  # several arms, several threads, one model
        self.adr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in model.JOINTS]

    def hits(self, q, grip: float = 0.0) -> list[str]:
        """What touches what in the pose ``q`` (rad), the gripper at ``grip`` (0 open, 1 closed). Empty: nothing."""
        return sorted(self.touching(q, grip))

    def touching(self, q, grip: float = 0.0) -> dict[str, float]:
        """The same, each with how far apart the two are (m; under 0: one is inside the other)."""
        with self._one:
            return self._touching(q, grip)

    def _touching(self, q, grip) -> dict[str, float]:
        mj, m, d = self.mj, self.m, self.d
        shape.set_fingers(m, d, shape.OPEN + float(np.clip(grip, 0, 1)) * (shape.CLOSED - shape.OPEN))
        for a, v in zip(self.adr, q):
            d.qpos[a] = v
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        out: dict[str, float] = {}
        for i in range(d.ncon):
            c = d.contact[i]
            names = []
            groups = []
            for g in (int(c.geom1), int(c.geom2)):
                b = m.body(m.geom_bodyid[g]).name
                k = _GROUP.get(b, 0)
                groups.append(k)
                n = m.geom(g).name
                names.append(f"the {n.replace('_', ' ')}" if n in ("camera", "collar", "collar_arm") else _NAME[k])
            a, b = groups
            if abs(a - b) <= 1:
                continue
            i0 = 0 if a > b else 1
            what = f"{names[i0]} - {names[1 - i0]}"
            out[what] = min(out.get(what, np.inf), float(c.dist))
        return out

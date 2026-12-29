"""What is drawn for an arm's camera and its holder: the meshes in this folder, their colours, and how to put them on an
arm. Drawn only: nothing here collides or weighs anything. What each file is, and its frame: README.md.

    from edwin_sim import meshes
    meshes.draw(spec, body, meshes.D435I, pos, R)                    # an MjSpec and one of its bodies
    meshes.draw(spec, body, meshes.COLLAR, tint=(0.75, 0.2, 0.18))   # parts without a colour of their own take ``tint``
"""

from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# The D435i's frame: origin the middle of its back face, looking along -z, y the picture's top, x the picture's right:
# the axes of a Genesis or OpenGL camera.
LENS = np.array([-0.0325, 0.0, -0.02505])      # its colour lens, on the front window (Intel's datasheet)

BLACK = (0.04, 0.04, 0.045)
# {file: its colour, or None: the arm's or team's own}
D435I = {"d435i_body": (0.80, 0.81, 0.83), "d435i_glass": BLACK, "d435i_rings": (0.52, 0.54, 0.58),
         "d435i_lenses": (0.10, 0.12, 0.20), "d435i_plug": BLACK}
COLLAR = {"collar_front": None, "collar_back": None, "collar_liner": (0.16, 0.16, 0.17),
          "collar_screws": (0.30, 0.30, 0.32)}


def draw(spec, body, parts: dict, pos=(0.0, 0.0, 0.0), R=None, tint=(0.45, 0.45, 0.47)) -> None:
    """Adds ``parts`` to ``body`` (of the MjSpec ``spec``), at ``pos``, turned by ``R`` (the mesh's axes, as columns)."""
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(np.eye(3) if R is None else R, float).reshape(9))
    for name, rgb in parts.items():
        spec.add_mesh(name=name, file=os.path.join(HERE, name + ".obj"))
        g = body.add_geom(name=name + " seen")
        g.type, g.meshname, g.pos, g.quat = mujoco.mjtGeom.mjGEOM_MESH, name, list(pos), list(quat)
        g.rgba = [*(tint if rgb is None else rgb), 1.0]
        g.mass, g.contype, g.conaffinity, g.group = 0.0, 0, 0, 2      # group 2: drawn, and it touches nothing

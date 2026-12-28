"""Which robot plays a scene: the scene config's ``robot``, ``so_101`` (the default) or ``gen3_lite``.

    Table.build("shape", robot="gen3_lite")          # edwin_sim
    settings: {robot: gen3_lite}                     # an edwin_game config

The scene, place and piece names, ``get_state``, ``do_move`` and ``tools.json`` are the same for both.
"""

from __future__ import annotations

import os

ROBOTS = ("so_101", "gen3_lite")
DEFAULT = "so_101"


def robot_of(config: dict | None) -> str:
    r = (config or {}).get("robot") or DEFAULT
    if r not in ROBOTS:
        raise ValueError(f"no robot {r}: {', '.join(ROBOTS)}")
    return r


def layout_of(robot: str):
    """The robot's table: where the arms stand, the places, the pieces' sizes (``layout.py`` or its sibling)."""
    if robot == DEFAULT:
        from edwin_sim import layout as L
    else:
        from edwin_sim import layout_gen3_lite as L
    return L


def reach_path(robot: str, scene: str) -> str:
    """The reach table of a scene: ``reach/<scene>.json`` for the SO-101, ``reach/<robot>/<scene>.json`` otherwise."""
    d = os.path.join(os.path.dirname(__file__), "reach")
    return os.path.join(d, f"{scene}.json") if robot == DEFAULT else os.path.join(d, robot, f"{scene}.json")

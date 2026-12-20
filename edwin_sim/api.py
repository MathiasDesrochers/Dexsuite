"""What an LLM will call: ``get_state`` and ``do_move``, on one built scene.

    from edwin_sim import api
    api.load("tictactoe", seed=0)
    api.get_state()
    api.do_move(arm=2, piece="X3", to="B2")

``tools.json`` (next to this file) is the tool schema for these two calls, in the format LLM APIs take.
The LLM never moves joints: ``do_move`` runs the whole scripted motion and answers ``{ok, reason, state_after}``.
"""

from __future__ import annotations

from edwin_sim.scene import Table

_T: dict = {"table": None}


def load(scene: str, seed: int = 0, cameras: bool = True, **config) -> Table:
    _T["table"] = Table.build(scene, seed=seed, cameras=cameras, **config)
    return _T["table"]


def table() -> Table:
    if _T["table"] is None:
        raise RuntimeError("no scene loaded: call edwin_sim.api.load(<scene>) first")
    return _T["table"]


def get_state() -> dict:
    """The scene name, the arms (id, team, home), the pieces (id, kind, colour, pose, the place it's on), the places
    (id, pose, occupied by what, blocked or not)."""
    return table().get_state()


def do_move(arm: int, piece: str, to: str) -> dict:
    """Arm ``arm`` takes ``piece`` and puts it on place ``to``; the other arms wait at home.

    Refuses before moving if the arm can't reach the piece or the target, if the piece isn't free, or if the target
    is occupied or blocked, and says why. ``ok`` is false if the piece ends more than 5 mm off its target.
    """
    r = table().do_move(int(arm), str(piece), str(to))
    return {"ok": r["ok"], "reason": r["reason"], "state_after": r["state_after"]}


def call(tool: str, args: dict) -> dict:
    """Dispatch one tool call by name, as an LLM API returns it."""
    if tool == "get_state":
        return get_state()
    if tool == "do_move":
        return do_move(args["arm"], args["piece"], args["to"])
    return {"ok": False, "reason": f"unknown tool {tool}"}

"""The one agent interface: ``act(view) -> Action``, and ``retry(view, refused, reason) -> Action`` after an illegal
move. Agents never touch the game: they get a view, they answer one move.

A new kind is one new file ``edwin_game/agents/<kind>.py`` that defines ``Agent`` (a subclass of ``BaseAgent``);
a config then names it with ``kind: <kind>``. The scripted kinds live together in ``scripted.py``.
"""

from __future__ import annotations

import importlib
import random
from dataclasses import dataclass, field


@dataclass
class Action:
    piece: str | None
    to: str | None
    note: str = ""                       # private: the agent's reasoning (summarized thinking) or a scripted reason
    llm: dict | None = None              # the exact request, the full response, usage, cost, latency
    failure: str = ""                    # why there is no move: "no tool call", "refusal: ...", "error: ..."
    final: bool = False                  # no retry after this one (a refusal, an API error)
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        r = {"piece": self.piece, "to": self.to}
        if self.note:
            r["note"] = self.note
        if self.failure:
            r["failure"] = self.failure
        if self.extra:
            r.update(self.extra)
        return r


class BaseAgent:
    kind = "base"

    def __init__(self, arm: int, spec: dict, seed: str, ctx=None):
        self.arm, self.spec, self.ctx = arm, dict(spec), ctx
        self.rng = random.Random(f"agent:{seed}:{arm}:{self.kind}")

    def start_game(self, game_info: dict):
        """Called once before the game's first turn with the setup record (rules, plans, teams)."""

    def act(self, view: dict) -> Action:
        raise NotImplementedError

    def retry(self, view: dict, refused: Action, reason: str) -> Action:
        legal = view["legal_moves"]
        if not legal:
            return Action(None, None, failure="no legal move", final=True)
        m = self.rng.choice(legal)
        return Action(m["piece"], m["to"], note=f"retry after: {reason}")

    def describe(self) -> dict:
        return {"kind": self.kind, **{k: v for k, v in self.spec.items() if k != "kind"}}


def agent_class(kind: str):
    from edwin_game.agents import scripted

    if kind in scripted.KINDS:
        return scripted.KINDS[kind]
    try:
        mod = importlib.import_module(f"edwin_game.agents.{kind}")
    except ModuleNotFoundError as e:
        raise ValueError(f"no agent kind {kind!r}: scripted {sorted(scripted.KINDS)} or a file "
                         f"edwin_game/agents/{kind}.py defining Agent") from e
    return mod.Agent


def make_agent(spec: dict, arm: int, seed: str, ctx=None) -> BaseAgent:
    return agent_class(spec["kind"])(arm, spec, seed, ctx)

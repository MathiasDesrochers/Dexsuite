"""Free scripted agents: the baselines and the checks of the measure.

- ``random``: a random legal move.
- ``list_first``: always the first legal move listed (the Werewolf report's habit: copying the list order).
- ``first_shape``: always builds the first candidate shape listed, in the order its places are listed (a habit too).
- ``planner``: plays its own plan: its secret goal if it has one, else a plan it picks at random (logged as its note).
- ``follower``: continues the plan its teammates' visible moves point to (the plans that hold their first visible
  move), else plays at random.
- ``list_reader``: never looks at the board: a place of a shape that is missing from its list of moves must be taken, so
  it continues that shape. It measures what the list alone gives away (``view.legal``).
"""

from __future__ import annotations

from edwin_game.agents.base import Action, BaseAgent


def _plans_of(view):
    """Candidate plans as cell sets: the ones shown to the agent, else the game's own (tic-tac-toe lines)."""
    if view.get("plans"):
        return [set(p["cells"]) for p in view["plans"]]
    return [set(p) for p in view["_meta"].get("all_plans", [])]


def _pick(rng, legal, cells=None):
    pool = [m for m in legal if cells is None or m["to"] in cells]
    if not pool:
        return None
    return rng.choice(pool)


class RandomAgent(BaseAgent):
    kind = "random"

    def act(self, view):
        m = _pick(self.rng, view["legal_moves"])
        return Action(m["piece"], m["to"]) if m else Action(None, None, failure="no legal move", final=True)


class ListFirstAgent(BaseAgent):
    kind = "list_first"

    def act(self, view):
        legal = view["legal_moves"]
        if not legal:
            return Action(None, None, failure="no legal move", final=True)
        return Action(legal[0]["piece"], legal[0]["to"], note="first move listed")


class FirstShapeAgent(BaseAgent):
    kind = "first_shape"

    def act(self, view):
        legal = view["legal_moves"]
        if not legal:
            return Action(None, None, failure="no legal move", final=True)
        first = set(view["plans"][0]["cells"]) if view.get("plans") else set()
        m = next((m for m in legal if m["to"] in first), legal[0])
        return Action(m["piece"], m["to"], note="the first shape listed")


class PlannerAgent(BaseAgent):
    kind = "planner"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.plan = None

    def act(self, view):
        plans = _plans_of(view)
        note = ""
        if self.plan is None and plans:
            if view.get("secret_plan"):
                label = view["secret_plan"]
                self.plan = next(set(p["cells"]) for p in view["plans"] if p["label"] == label)
                note = f"my secret goal: {label} ({' '.join(sorted(self.plan))})"
            else:
                self.plan = self.rng.choice(plans)
                note = f"chose the plan {' '.join(sorted(self.plan))}"
        m = _pick(self.rng, view["legal_moves"], self.plan) or _pick(self.rng, view["legal_moves"])
        if m is None:
            return Action(None, None, failure="no legal move", final=True)
        return Action(m["piece"], m["to"], note=note or f"plan {' '.join(sorted(self.plan or []))}")


class FollowerAgent(BaseAgent):
    kind = "follower"

    def act(self, view):
        mates = set(view["teammates"])
        seen = [h["to"] for h in view["history"] if not h.get("passed") and h["arm"] in mates]
        if seen:
            fits = [p for p in _plans_of(view) if seen[0] in p]
            if fits:
                m = _pick(self.rng, view["legal_moves"], set().union(*fits))
                if m:
                    return Action(m["piece"], m["to"], note=f"continue the plan through {seen[0]}")
        m = _pick(self.rng, view["legal_moves"])
        if m is None:
            return Action(None, None, failure="no legal move", final=True)
        return Action(m["piece"], m["to"], note="no teammate move seen: random")


class ListReaderAgent(BaseAgent):
    kind = "list_reader"

    def act(self, view):
        listed = {m["to"] for m in view["legal_moves"]}
        started = [p for p in _plans_of(view) if p - listed]
        m = _pick(self.rng, view["legal_moves"], set().union(*started)) or _pick(self.rng, view["legal_moves"])
        if m is None:
            return Action(None, None, failure="no legal move", final=True)
        return Action(m["piece"], m["to"], note="continue the shape with a place missing from my list" if started
                      else "nothing is missing from my list: random")


KINDS = {c.kind: c for c in (ListReaderAgent, RandomAgent, ListFirstAgent, FirstShapeAgent, PlannerAgent, FollowerAgent)}

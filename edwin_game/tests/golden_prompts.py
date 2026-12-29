"""Fingerprints of every request the Claude agent sends in today's shared view, to prove a change leaves them as they were.

``golden_prompts.json`` was made with the code of ``edwin/models`` @ e53f499, before ``view.kind`` existed:

    PYTHONPATH=<a worktree at e53f499> python edwin_game/tests/golden_prompts.py > edwin_game/tests/golden_prompts.json

Each fingerprint covers a whole game: the system prompt, every message (retries after a refusal included), the tool and
the call's settings, in order.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tempfile

GAMES = {
    "team_build": ("team_build", {}, (1, 3)),
    "team_build_blocked": ("team_build", {"random_blocked": 2, "secret": "none", "list_pieces": "all"}, (1, 3)),
    "team_build_four": ("team_build", {"teams": {"A": [1, 2, 3, 4]}, "turn_order": [2, 4, 1, 3], "plan_shape": "T4"},
                        (1, 2, 3, 4)),
    "tictactoe": ("tictactoe", {"blocked": ["A2"]}, (1, 2, 3, 4)),
    "tictactoe4": ("tictactoe", {"n": 4, "start": {"B2": "A", "C3": "B"}}, (1, 2, 3, 4)),
    "connect4": ("connect4", {}, (1, 2, 3, 4)),
}
# The fingerprints are the bare SO-101's: with its camera an arm reaches a little less, so fewer moves are listed (S14).
GAMES = {k: (game, {**settings, "arm_camera": False}, arms) for k, (game, settings, arms) in GAMES.items()}
VIEWS = {
    "default": {},
    "canonical": {"order": "canonical"},
    "plans_first": {"order": "shuffled", "plan_order": "canonical"},
    "hidden": {"hide": "teammate_first"},
    "no_history": {"hide": "teammates", "history": "none", "tool_text": "neutral"},
    "blind": {"board": "blind"},
    "blind_generic": {"board": "blind", "blind": {"refusal": "generic", "show_turn": True, "show_moves_left": True}},
    "own_system": {"system": "Arm {arm}.\n{rules}"},
}
SEEDS = (0, 1, 2)


class Recorder:
    """A fake client: answers a listed move, now and then a wrong place, a wrong piece or no call at all."""

    def __init__(self, seed):
        self.rng, self.calls = random.Random(seed), []
        self.messages = self

    def create(self, **params):
        import anthropic

        self.calls.append(json.loads(json.dumps(params)))
        props = params["tools"][0]["input_schema"]["properties"]
        text = params["messages"][0]["content"]
        piece, to = self.rng.choice(re.findall(r"^- (\S+) -> (\S+)$", text, re.M))
        x = self.rng.random()
        if x < 0.08:
            to = "Z9"
        elif x < 0.16:
            to = "A1" if "c1" not in text else "c1"
        elif x < 0.22:
            piece = "red9"
        content = [{"type": "tool_use", "id": f"t{len(self.calls)}", "name": "do_move",
                    "input": {"arm": props["arm"]["enum"][0], "piece": piece, "to": to}}]
        if x > 0.95:
            content = [{"type": "text", "text": "Hmm."}]
        return anthropic.types.Message.model_validate(
            {"id": "m", "type": "message", "role": "assistant", "model": params["model"], "content": content,
             "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def fingerprints(seeds=SEEDS) -> dict:
    from edwin_game import run as R
    from edwin_game.spend import Spender

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for g, (game, settings, arms) in GAMES.items():
            for v, view in VIEWS.items():
                for seed in seeds:
                    client = Recorder(f"{g}:{v}:{seed}")
                    ctx = R.Ctx("golden", Spender("golden", 100.0, 1000.0, os.path.join(tmp, "ledger.jsonl")), client)
                    cfg = {"game": game, "settings": settings, "view": view, "conditions": {"c": {}}, "retries": 1,
                           "agents": {a: {"kind": "claude", "say_why": seed == 1} for a in arms}}
                    R.play_game(cfg, R.condition(cfg, "c"), seed, ctx, os.path.join(tmp, "g.jsonl"))
                    text = json.dumps(client.calls, sort_keys=True)
                    out[f"{g}/{v}/{seed}"] = [len(client.calls), hashlib.sha256(text.encode()).hexdigest()[:16]]
    return out


if __name__ == "__main__":
    json.dump(fingerprints(), sys.stdout, indent=0)

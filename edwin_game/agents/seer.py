"""``seer``: a free agent that decides from its own picture and from nothing else of the board (``picread``): the whole
loop (look, decide, move) without an LLM. With ``view.legal: all`` its list doesn't say which places are taken, so a
picture of another turn, game or seat shows as a refused move.

Team build: it goes on with the shape it sees started, else starts the first one listed. The other games: a free place at
random."""

from __future__ import annotations

from edwin_game.agents.base import Action, BaseAgent
from edwin_game.picread import read


class SeerAgent(BaseAgent):
    kind = "seer"

    def start_game(self, game_info):
        self.scene, self.config = game_info["scene"], game_info["scene_config"]
        self.rows = 6 if game_info["game"] == "connect4" else 1

    def act(self, view):
        from edwin_game.views import is_own

        if not view["picture"]:
            raise ValueError("a seer needs a picture: view.kind own_picture or world_picture")
        seen = read(view["picture"], self.scene, self.config, self.arm, view["kind"])
        if is_own(view):                            # it thinks in the words of its message
            from edwin_game.seats import own_name

            seen = {own_name(self.scene, self.arm, p, self.config, None): v for p, v in seen.items()}
        free = [m for m in view["legal_moves"] if len(seen[m["to"]]) < self.rows]
        taken = sorted(p for p, v in seen.items() if v)
        note = f"I see pieces on {'; '.join(taken) or 'no place'}"
        plans = [set(p["cells"]) for p in view.get("plans") or []]
        if plans:
            plan = max(plans, key=lambda p: len(p & set(taken)))        # the first listed if none is started
            free = [m for m in free if m["to"] in plan] or free
        if not free:
            return Action(None, None, note=note, failure="it sees no free place", final=True)
        m = self.rng.choice(free)
        return Action(m["piece"], m["to"], note=note)


Agent = SeerAgent

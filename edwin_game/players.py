"""Players and arms. A **player** is one LLM, 1 to 4; an **arm** is the motors. On most tables they are the same number.
With ``arms: 3`` (in a game's settings and in its scene's config) three Gen3 lite play for four players: players 1 and 3
have arms 1 and 3, players 2 and 4 share arm 2, which turns to its right for one and to its left for the other.

Everywhere in a game ``arm``, ``owner``, ``agents``, ``teams`` and ``turn_order`` mean the player. Only what drives a motor
or takes a picture asks ``arm_of``. The numbers are ``edwin_sim/three_arms.json``'s.

Also here: the words for a player. ``view.calls_them: arm | player`` picks how a prompt calls the ones around the table
(default ``arm``; with ``arms: 3``, ``player``, the only one that is true there). ``player`` works with four arms too, so the
two tables can be played with the same words. No text says that two players share an arm, or where another player sits:
the others are 'your teammate' and 'an opponent'.
"""

from __future__ import annotations

import functools
import json
import os
import re

FILE = os.path.join(os.path.dirname(__file__), "..", "edwin_sim", "three_arms.json")
CALLS = ("arm", "player")


# ---------------------------------------------------------------------- who has which arm
@functools.lru_cache(maxsize=1)
def numbers() -> dict:
    with open(os.path.normpath(FILE)) as f:
        return json.load(f)


def shared(config: dict | None) -> bool:
    """Is it the table with three arms? ``config``: a game's settings or a scene's config."""
    n = (config or {}).get("arms")
    if n in (None, 4):
        return False
    if n != 3:
        raise ValueError(f"arms: {n} (3: two players share arm 2; 4, the default: an arm each)")
    if (config.get("robot") or "so_101") != "gen3_lite":
        raise ValueError("arms: 3 is the Gen3 lite's table: say robot: gen3_lite")
    return True


def _of(player: int) -> dict:
    p = numbers()["players"].get(str(player))
    if p is None:
        raise ValueError(f"no player {player}: players are 1 to 4")
    return p


def arm_of(player: int, config: dict | None) -> int:
    """The arm that moves this player's pieces and takes its pictures."""
    return int(_of(player)["arm"]) if shared(config) else int(player)


def look_of(player: int, config: dict | None) -> str | None:
    """``right`` or ``left``: which way the shared arm turns for this player's picture; None for an arm of its own."""
    return _of(player).get("look") if shared(config) else None


def seat_of(player: int, config: dict | None) -> int:
    """The side of the table this player is told it from: where its picture is taken from."""
    return int(_of(player).get("sees_as", _of(player)["arm"])) if shared(config) else int(player)


def waiting(scene: str) -> dict[int, list]:
    """{player: [(x, y), ...]} of the pieces of the players who share an arm."""
    return {int(p): [tuple(xy) for xy in v] for p, v in numbers()["boards"][scene]["waiting"].items()}


def look_q(scene: str, side: str) -> list[float]:
    """The shared arm's joint angles when it looks at this board for one of its players."""
    looks = numbers()["boards"][scene].get("looks")
    if not looks or not looks.get(side):
        raise ValueError(f"no look to the {side} for {scene} yet (edwin_sim/three_arms.json)")
    return [float(q) for q in looks[side]["q_rad"]]


# ---------------------------------------------------------------------- the words
def calls_them(view: dict | None, config: dict | None) -> str:
    said = (view or {}).get("calls_them")
    if said not in (None, *CALLS):
        raise ValueError(f"view.calls_them: {said} ({' | '.join(CALLS)})")
    if shared(config):
        if said == "arm":
            raise ValueError("view.calls_them: arm isn't true with arms: 3 (four players, three arms)")
        return "player"
    return said or "arm"


_FIRST = re.compile(r"You control (.*?)one of four .*? robot arms around a table\.")
_SIDES = re.compile(r" \((?:row|column) [^()]*nearest arm[^()]*\)")              # who sits where: not said
_ARM = re.compile(r"(?<!\{)(?<!robot )\b(an? |An? )?([Aa])rm(s?)\b(?! (?:then )?runs the whole motion)")
COUNT = {1: "one", 2: "two", 3: "three", 4: "four"}


def _player(m: re.Match) -> str:
    a = (m[1] or "").replace("an ", "a ").replace("An ", "A ")
    return a + ("P" if m[2] == "A" else "p") + "layer" + m[3]


def in_players(text: str, players: int = 4) -> str:
    """A text about arms as one about players. The robot arm that makes the move stays one."""
    text = _FIRST.sub(lambda m: f"You are {m[1]}one of {COUNT[players]} players around a table. Each player moves its "
                                "pieces with a robot arm.", text)
    return _ARM.sub(_player, _SIDES.sub("", text))


def rename(x):
    """A board's JSON with ``player`` for its ``arm`` keys."""
    if isinstance(x, dict):
        return {("player" if k == "arm" else k): rename(v) for k, v in x.items()}
    return [rename(v) for v in x] if isinstance(x, list) else x


# where the shared names are on a picture from straight above, said without who sits where
WORLD_PICTURE = "Board: the picture shows the table from straight above: {where}. {colours}"
WORLD_WHERE = {"grid": "row A is at the bottom, column 1 on the left",
               "rack": "column c1 is at the bottom left, column c7 at the top right"}


def own_words(game, player: int, numbers_too: bool = False) -> dict:
    """What ``own_text.TEXT`` and ``seats.WORDS`` say in ``player`` words, for one player of a game (an ``own_words`` dict)."""
    from edwin_game import own_text, seats

    n = len(game.active_arms)
    out = {k: in_players(v, n) for k, v in own_text.TEXT.items()}
    out.update(
        each_side="You are told the table as you see it from your side; another player may see it from another side.",
        picture="Board: the picture shows the table from your side: what is near you is at the bottom, your left is on the "
                "left. {colours}")
    mates = game.teammates(player)
    names, marks = {"you": f"you (player {player})" if numbers_too else "you"}, {"m_you": "Y"}
    for other in seats.ARMS:
        if other == player:
            continue
        side, mate = seats._side(player, other), other in mates
        name = ("your teammate" if len(mates) == 1 else "a teammate") if mate else "an opponent"
        names[side] = f"player {other} ({name})" if numbers_too else name
        marks["m_" + side] = "T" if mate else "O"
    return {**{k: v for k, v in out.items() if v != own_text.TEXT[k]}, **names, **marks, "json_who": "player"}

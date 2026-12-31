"""Players and arms. A **player** is one LLM, 1 to 4; an **arm** is the motors. On most tables they are the same number.
With ``arms: 3`` (in a game's settings and in its scene's config) three Gen3 lite play for four players: players 1 and 3
have arms 1 and 3, players 2 and 4 share arm 2, which turns to its right for one and to its left for the other.

On the table where the broken arm looks (``table: square_eye``) player 4's pictures are that arm's (``eye_of``), and arm 2 moves its pieces.

Everywhere in a game ``arm``, ``owner``, ``agents``, ``teams`` and ``turn_order`` mean the player. Only what drives a motor
or takes a picture asks ``arm_of`` (or ``eye_of``). The numbers are ``edwin_sim/three_arms.json``'s
(``edwin_sim/three_arms.py``).

Also here: the words for a player. ``view.calls_them: arm | player`` picks how a prompt calls the ones around the table
(default ``arm``; with ``arms: 3``, ``player``, the only one that is true there). ``player`` works with four arms too, so the
two tables can be played with the same words. No text says that two players share an arm, or where another player sits:
the others are 'your teammate' and 'an opponent'.
"""

from __future__ import annotations

import re

from edwin_sim import three_arms

CALLS = ("arm", "player")


# ---------------------------------------------------------------------- who has which arm
def shared(config: dict | None) -> bool:
    """Is it the table with three arms? ``config``: a game's settings or a scene's config."""
    on = three_arms.is_on(config)
    if on and config.get("robot") != "gen3_lite":
        raise ValueError("arms: 3 is the Gen3 lite's table: say robot: gen3_lite")
    return on


def arm_of(player: int, config: dict | None) -> int:
    """The arm that moves this player's pieces and takes its pictures."""
    return three_arms.arm_of(player) if shared(config) else int(player)


def look_of(player: int, config: dict | None) -> str | None:
    """``right`` or ``left``: which way the shared arm turns for this player's picture; None for an arm of its own."""
    return three_arms.look_of(player, three_arms.table_of(config)) if shared(config) else None


def eye_of(player: int, config: dict | None) -> str | None:
    """The arm that takes this player's pictures and never moves, if it isn't the one that moves its pieces."""
    return three_arms.eye_of(player, three_arms.table_of(config)) if shared(config) else None


def seat_of(player: int, config: dict | None) -> int:
    """The side of the table this player is told it from: where its picture is taken from."""
    return three_arms.sees_as(player, three_arms.table_of(config)) if shared(config) else int(player)


def who_does_what(player: int, config: dict | None) -> str:
    """Where one arm looks and another moves, for people (the log, the film, the page), never for a player: "player 4 decides from arm 1's
    camera, arm 4 moves its cube". '' for a player whose own arm does both. The numbers are those painted on the lab's arms."""
    eye = eye_of(player, config)
    if not eye:
        return ""
    table = three_arms.table_of(config)
    given = {int(v) for v in (config.get("seats") or {}).values()}           # with other seats, the arm that looks is the one that's left
    looks = ({1, 2, 3, 4} - given).pop() if len(given) == 3 else three_arms.real_number(eye, table)
    return (f"player {player} decides from arm {looks}'s camera, "
            f"arm {(config.get('seats') or {}).get(arm_of(player, config), three_arms.real_number(arm_of(player, config), table))} moves its cube")


def all_who(settings) -> list:
    """That sentence for every player of every condition it is true for, each once: for a run's summary."""
    return list(dict.fromkeys(w for s in settings for p in (1, 2, 3, 4) if (w := who_does_what(p, s))))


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

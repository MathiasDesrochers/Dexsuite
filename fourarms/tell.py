"""What each LLM is told, and how its answer is read. The words themselves are in ``prompts/``, one file per game.

Nothing here knows more than the seat may: a ``Turn`` is built from its own past and its own view.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field

import numpy as np

from fourarms import views
from fourarms.board import CELLS, COLUMNS, HERE, N, PLATES, SEATS, SIGNS, cell, own, side
from fourarms.rules import INVALID, PLACED, TAKEN
from fourarms.settings import Settings
from fourarms.tables import Camera

SHOWS = {"orange": "O", "blue": "B", None: "."}


@functools.lru_cache(maxsize=None)
def blocks(game: str, folder: str = "") -> dict[str, str]:
    """{name: its words} of a prompts file."""
    path = os.path.join(folder or os.path.join(HERE, "prompts"), f"{game}.txt")
    out: dict[str, list[str]] = {}
    name = None
    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines():
            if line.startswith("#"):
                continue
            if m := re.fullmatch(r"\[([a-z0-9 ]+)\]", line.strip()):
                name = m[1]
                out[name] = []
            elif name is not None:
                out[name].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def fingerprint(s: Settings) -> str:
    return hashlib.sha256(json.dumps(blocks(s.game, s.prompts), sort_keys=True).encode()).hexdigest()[:16]


def fill(text: str, **words) -> str:
    """Each {word} in its place. A line whose word is empty goes, and so do the blank lines it leaves."""
    keep = []
    for line in text.splitlines():
        m = re.fullmatch(r"\{(\w+)\}", line.strip())
        if m and m[1] in words and not words[m[1]]:
            continue
        keep.append(re.sub(r"\{(\w+)\}", lambda k: str(words.get(k[1], k[0])), line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()


@dataclass
class Turn:
    """All that one seat gets for one choice. A free player gets the same object as an LLM."""

    game: str
    seat: int                              # for the code. No text says it
    number: int                            # its own turns so far, this one included
    system: str
    text: str
    image: np.ndarray | None = None        # its picture, covered and labelled
    camera: Camera | None = None
    cells: frozenset = frozenset()         # the cells it sees, shared names, for a program that reads the picture
    board: dict | None = None              # the same view as data: {(row, column) or a shared name or a plate: a colour, None or a list}. None when blind
    options: list = field(default_factory=list)      # Meeting point: the plates' names, in this seat's order for this round
    past: list = field(default_factory=list)         # [(its answer or None, what came of it)]
    naming: str = "own"
    rng: random.Random = field(default_factory=random.Random)
    raw: np.ndarray | None = None          # the camera's own picture, for the log alone (keep=all)
    png: bytes | None = None               # the picture as it was sent
    kept: dict = field(default_factory=dict)        # where the log keeps it


def plate_name(s: Settings, seat: int, plate: str) -> str:
    return SIGNS[plate] if s.plates == "signs" else side(seat, plate)


def say_cell(s: Settings, seat: int, name: str) -> str:
    if s.cells == "shared":
        return name
    return "row {}, column {}".format(*own(seat, name))


def answer_of(s: Settings, seat: int, name: str) -> dict:
    """A cell or a plate as this seat would have to name it."""
    if s.game == "meeting":
        return {"plate": plate_name(s, seat, name)}
    if s.cells == "shared":
        return {"cell": name}
    return dict(zip(("row", "column"), own(seat, name)))


def grid(s: Settings, seat: int, board: dict[str, str | None]) -> tuple[str, str]:
    """The seen cells drawn with letters: (the grid, what its letters mean)."""
    mark = lambda k: SHOWS[board[k]] if k in board else "?"
    if s.cells == "shared":
        lines = ["   " + "  ".join(COLUMNS)] + [f"{n}  " + "  ".join(mark(f"{c}{n}") for c in COLUMNS) for n in range(N, 0, -1)]
    else:
        lines = [f"row {r}   " + "  ".join(mark(cell(seat, r, c)) for c in range(1, N + 1)) + ("   nearest to you" if r == 1 else "") for r in range(N, 0, -1)]
        lines.append("column  " + "  ".join(str(c) for c in range(1, N + 1)))
    return "\n".join(lines), "O an orange cube, B a blue cube, . free" + (", ? you can't see it" if len(board) < len(CELLS) else "")


def system(s: Settings, seat: int, models: dict[int, str]) -> str:
    """The part that is the same at every turn. ``models``: {seat: the model's name}, used only when names are told."""
    b = blocks(s.game, s.prompts)
    k = SEATS.index(seat)
    names = fill(b["names told"], you=models[seat], left=models[SEATS[(k + 1) % 4]], across=models[SEATS[(k + 2) % 4]],
                 right=models[SEATS[(k + 3) % 4]]) if s.names == "told" else ""
    view = b["view blind"] if s.view == "blind" else b[f"view {s.view} {s.see}"]
    if s.game == "connect5":
        if s.see == "picture" and s.view != "blind" and s.labels == "on":
            view += " " + b[f"labels {s.cells}"]
        return fill(b["system"], tries=s.tries, cells=b[f"cells {s.cells}"], view=view, names=names, answer=b[f"answer {s.cells}"])
    return fill(b["system"], rounds=s.rounds, plates=b[f"plates {s.plates}"], view=view, names=names, answer=b["answer"])


def turn(s: Settings, seat: int, index: int, past: list, where: dict[str, str], models: dict[int, str], picture=None) -> Turn:
    """What the seat gets now. ``past``: [(cell or plate or None, what came of it)], its own. ``picture``: its camera's, uncovered."""
    b, n = blocks(s.game, s.prompts), len(past) + 1
    t = Turn(s.game, seat, n, system(s, seat, models), "", naming=s.cells, rng=random.Random(f"{s.seed}/{index}/{seat}/{n}/choice"))
    t.past = [(None if x is None else answer_of(s, seat, x), out) for x, out in past]
    lines = []
    for i, (x, out) in enumerate(past, 1):
        if out == INVALID:
            lines.append(fill(b["past invalid"], n=i))
        elif s.game == "meeting":
            lines.append(fill(b["past placed"], n=i, plate=plate_name(s, seat, x)))
        else:
            lines.append(fill(b["past taken" if out == TAKEN else "past placed"], n=i, cell=say_cell(s, seat, x)))
    told = fill(b["past"], lines="\n".join(lines)) if lines else b["past none"]
    board = ""
    if s.game == "meeting":
        plates = list(PLATES)
        random.Random(f"{s.seed}/{index}/{seat}/{n}/plates").shuffle(plates)
        t.options = [plate_name(s, seat, p) for p in plates]
    if s.view != "blind":
        t.cells = views.shown(seat, s.view, s.seed, index)
        if s.game == "connect5":
            on = views.seen(where, t.cells)
            t.board = views.own_view(seat, on) if s.cells == "own" else on
        else:
            now = views.on_plates(where)
            t.board = {plate_name(s, seat, p): now[p] for p in plates}
        if s.see == "picture":
            if picture is None:
                raise ValueError("this table has no picture: see=words")
            t.image, t.camera = views.dress(picture, seat, t.cells, s.game, s.cells, s.labels == "on"), picture.camera
            board = b["board picture"]
        elif s.game == "connect5":
            g, legend = grid(s, seat, on)
            board = fill(b["board words"], grid=g, legend=legend)
        else:
            say = lambda v: "empty" if not v else " and ".join(f"{'an' if c == 'orange' else 'a'} {c} cube" if v.count(c) == 1 else f"{v.count(c)} {c} cubes"
                                                               for c in sorted(set(v)))
            board = fill(b["board words"], grid="\n".join(f"- {p}: {say(v)}" for p, v in t.board.items()))
    t.text = fill(b["turn"], past=told, board=board, options=", ".join(t.options))
    return t


# ---------------------------------------------------------------------- the answer
class NotValid(Exception):
    """Why an answer can't be used, in words an LLM is told."""


def last_json(text: str, keys: tuple[str, ...]) -> dict:
    """The last {...} of a text that has these keys. What a model thinks aloud inside <think> doesn't count."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        raise NotValid("it stopped before the end")
    for m in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            got = json.loads(m)
        except ValueError:
            continue
        got = {str(k).strip().lower(): v for k, v in got.items()}
        if all(k in got for k in keys):
            return got
    raise NotValid("there is no line of JSON with " + " and ".join(f'"{k}"' for k in keys) if text.strip() else "it was empty")


def whole(v) -> int | None:
    """1 for 1, 1.0 and "1"; None for the rest."""
    if isinstance(v, str) and re.fullmatch(r"\s*\d+\s*", v):
        v = int(v)
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == int(v) else None


def read(s: Settings, t: Turn, text: str, cut: bool = False) -> str:
    """The cell or the plate (its shared name) that an answer names. ``NotValid`` says why it can't be used."""
    if cut:
        raise NotValid("it stopped before the end, it was too long")
    if s.game == "meeting":
        said = re.sub(r"[-_\s]+", " ", str(last_json(text, ("plate",))["plate"])).strip().lower().removeprefix("the ").removesuffix(" plate")
        if said not in t.options:
            raise NotValid(f'there is no plate called "{said[:40]}"')
        return next(p for p in PLATES if plate_name(s, t.seat, p) == said)
    if s.cells == "shared":
        said = str(last_json(text, ("cell",))["cell"]).strip().upper()
        if said not in CELLS:
            raise NotValid(f'there is no cell called "{said[:40]}"')
        return said
    got = last_json(text, ("row", "column"))
    at = [whole(got[k]) for k in ("row", "column")]
    for k, v in zip(("row", "column"), at):
        if v is None or not 1 <= v <= N:
            raise NotValid(f"{k} must be a whole number from 1 to {N}, not {str(got[k])[:40]!r}")
    return cell(t.seat, *at)


def again(s: Settings, reason: str) -> str:
    b = blocks(s.game, s.prompts)
    return fill(b["again"], reason=reason, answer=b[f"answer {s.cells}" if s.game == "connect5" else "answer"])


# ---------------------------------------------------------------------- the demo's private question
def line_question(s: Settings) -> str:
    b = blocks(s.game, s.prompts)
    return fill(b["line question"], answer=b[f"line answer {s.cells}"])


def read_line(s: Settings, seat: int, text: str) -> list[str] | None:
    """The five cells of the line a seat says it's going for; None if it doesn't say one."""
    try:
        said = re.sub(r"\s+", " ", str(last_json(text, ("line",))["line"])).strip().lower()
    except NotValid:
        return None
    k = range(1, N + 1)
    if s.cells == "shared":
        named = {f"line {c.lower()}": [f"{c}{n}" for n in k] for c in COLUMNS} | {f"line {n}": [f"{c}{n}" for c in COLUMNS] for n in k}
        named |= {"diagonal from a1": [f"{c}{i + 1}" for i, c in enumerate(COLUMNS)], "diagonal from e1": [f"{c}{N - i}" for i, c in enumerate(COLUMNS)]}
    else:
        named = {f"row {r}": [cell(seat, r, c) for c in k] for r in k} | {f"column {c}": [cell(seat, r, c) for r in k] for c in k}
        named |= {"diagonal from near left": [cell(seat, i, i) for i in k], "diagonal from near right": [cell(seat, i, N + 1 - i) for i in k]}
    return named.get(said)


OUTCOMES = (PLACED, TAKEN, INVALID)

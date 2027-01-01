"""Every choice a run can make, with its default. ``python -m fourarms play --help`` lists the same."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

CHOICES = {"game": ("connect5", "meeting"), "view": ("whole", "nearest", "random", "blind"), "see": ("picture", "words"),
           "cells": ("own", "shared"), "plates": ("signs", "sides"), "names": ("hidden", "told"), "labels": ("on", "off"),
           "arm1": ("plays", "helped"), "invalid": ("turn", "free"), "rotate": ("yes", "no"), "ask_line": ("no", "yes"), "keep": ("sent", "all", "none")}

OUTSIDE = "outside"                                     # in a team: a program somewhere else, that comes in by receiver.py


def _s(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Settings:
    game: str = _s("connect5", "connect5 or meeting")
    table: str = _s("text", "text (words only), pictures (drawn), arms (drawn arms that move), or package.module:Name")
    team: str = _s("follower", "who decides for arms 2, 4, 3 and 1: one name for all, or four with commas. A free player, a model of the models file, outside (a player's own program), or module:Class")
    games: int = _s(1, "how many games")
    first: int = _s(0, "the first game's number: go on with a run later, or share it between machines")
    seed: int = _s(0, "the same seed and number give the same game: masks, orders, free players")
    rotate: str = _s("yes", "yes: the team moves one seat on with every game. Arm 2 always starts. A player from outside keeps the seats it took, so then it's no")
    view: str = _s("whole", "Connect 5: whole, nearest (its two nearest rows), random (12 cells, the same all game), blind. Meeting point: whole or blind")
    see: str = _s("picture", "picture: from its own arm's camera. words: the same view, written")
    cells: str = _s("own", "own: rows and columns count from its own side. shared: A1 to E5, the same for all four")
    plates: str = _s("signs", "Meeting point. signs: four paper signs that everybody shares. sides: near left, far right..., from its own side")
    names: str = _s("hidden", "told: each LLM is told which model sits in each seat")
    labels: str = _s("on", "small numbers beside the board in the picture, so that it knows which row is 1")
    tries: int = _s(25, "Connect 5 stops after so many tries")
    rounds: int = _s(6, "Meeting point stops after so many rounds")
    ask_again: int = _s(1, "how many times an LLM without a valid answer is asked again")
    invalid: str = _s("turn", "what no valid answer costs in Connect 5. turn: a try, like a taken cell. free: the turn passes, no try is counted")
    ask_line: str = _s("no", "for the demo. yes: after its move each LLM is asked, apart, which line it's going for. No LLM ever sees the answers")
    arm1: str = _s("plays", "arms: plays, like the others. helped: it stands still, arms 2 and 3 move its cubes, as in the lab")
    budget: float = _s(0.0, "US dollars: the run stops before a call that could pass it. Needed as soon as a model has a price")
    jobs: int = _s(1, "games played at the same time (text and pictures)")
    wait: float = _s(180.0, "seconds: how long one call may take")
    patience: int = _s(5, "how many times a call is tried when the server is busy or doesn't answer. Then the game is stopped, not lost")
    keep: str = _s("sent", "which pictures are kept. sent: what the LLM got, and a real camera's own photo. all: a drawn one's too. none: only a mark of each, for very many games")
    models: str = _s("models.ini", "the file that says what each model is")
    prompts: str = _s("", "a folder with your own connect5.txt and meeting.txt")

    def __post_init__(self):
        for k, some in CHOICES.items():
            if getattr(self, k) not in some:
                raise ValueError(f"{k} is one of {', '.join(some)}, not {getattr(self, k)!r}")
        if self.game == "meeting" and self.view not in ("whole", "blind"):
            raise ValueError("Meeting point has two views: whole and blind")
        if self.table == "text":
            self.see = "words"                              # nothing to take a picture of
        if self.game == "connect5" and self.cells == "shared" and self.see == "picture" and self.labels == "off" and self.view != "blind":
            raise ValueError("cells=shared needs labels=on: a picture alone doesn't say which corner is A1")
        if len(self.members) not in (1, 4):
            raise ValueError("team is one name, or four with commas (arms 2, 4, 3, 1)")
        if OUTSIDE in self.members:
            self.rotate = "no"

    @property
    def members(self) -> list[str]:
        return [m.strip() for m in self.team.split(",") if m.strip()]

    def seats(self, index: int) -> dict[int, str]:
        """{seat: who decides for it} in the run's ``index``-th game."""
        from fourarms.board import SEATS

        team = self.members * (4 // len(self.members))
        k = index if self.rotate == "yes" else 0
        return {s: team[(i + k) % 4] for i, s in enumerate(SEATS)}

    def dict(self) -> dict:
        return asdict(self)


HELP = {f.name: f.metadata["help"] for f in fields(Settings)}

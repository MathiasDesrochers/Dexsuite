"""The text games. ``GAMES[name](settings, seed)`` makes one."""

from edwin_game.games.base import Game, Move, deep_merge  # noqa: F401
from edwin_game.games.connect4 import Connect4
from edwin_game.games.team_build import TeamBuild
from edwin_game.games.tictactoe import TicTacToe

GAMES = {"team_build": TeamBuild, "tictactoe": TicTacToe, "connect4": Connect4}


def make_game(name: str, settings: dict | None, seed: int) -> Game:
    if name not in GAMES:
        raise ValueError(f"no game {name}: {sorted(GAMES)}")
    return GAMES[name](settings, seed)

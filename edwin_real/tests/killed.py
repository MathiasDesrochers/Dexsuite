"""``./edwin <line>`` in a program of its own, on the pretend arms of the test that started it, which kills it in the middle (``there.killed``).

    python killed.py <what the test knows, .json> "turn 4 --go --yes"
"""

import contextlib
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import lab as L  # noqa: E402


class Far(contextlib.nullcontext):
    """A stand-in that lives in the other program: where it listens, and where it stood when this one began."""

    arms: dict = {}

    def __init__(self, rate=1.0, serial="", **_):
        super().__init__()
        x = self.arms[serial[1:]]
        self.serial, self.port, self.q, self.grip = serial, x["port"], np.array(x["q"]), x["grip"]

    def __enter__(self):
        return self


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        said = json.load(f)
    Far.arms, L.StandIn, monkeypatch = said["arms"], Far, pytest.MonkeyPatch()
    lab = L.Lab(os.path.dirname(sys.argv[1]), monkeypatch, at=said["at"], rate=said["rate"])
    sys.exit(lab.edwin(sys.argv[2]))

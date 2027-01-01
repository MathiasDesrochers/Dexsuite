"""One game, one file, one JSON object a line, written as the game goes. A game can be played again from its file alone.

    scenario     what the game was: rules, order, seed, what each seat may see, every setting
    seat         who decided there: its model, how it was called, all it was told that doesn't change
    turn         one choice: what the seat got, what it answered, what came of it, which arm moved which cube
    round        Meeting point: where the four cubes are after a round
    outcome      how it ended, the counts, what it cost

What a list of fields asks for and nobody could say is written "not known", never left out.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import threading

NOT_KNOWN = "not known"


def clean(v):
    """For JSON: sets, tuples and NumPy's numbers as plain ones."""
    if isinstance(v, dict):
        return {str(k) if not isinstance(k, tuple) else "row {}, column {}".format(*k): clean(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(clean(x) for x in v)
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v.item() if hasattr(v, "item") else v


class Log:
    def __init__(self, folder: str, name: str):
        self.folder, self.name = folder, name
        os.makedirs(os.path.join(folder, "games"), exist_ok=True)
        self.path = os.path.join(folder, "games", f"{name}.jsonl")
        self.lock = threading.Lock()
        open(self.path, "w", encoding="utf-8").close()

    def write(self, kind: str, **what) -> None:
        with self.lock, open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"kind": kind, **clean(what)}, ensure_ascii=False) + "\n")

    def picture(self, image, name: str, keep: bool = True) -> dict:
        """Keeps a picture beside the log: {"file", "sha"}. Not ``keep``: only its mark, the drawn table can draw it again."""
        sha = hashlib.sha256(image.tobytes()).hexdigest()[:16]
        if not keep:
            return {"file": None, "sha": sha}
        from PIL import Image

        here = os.path.join(self.folder, "pictures", self.name)
        os.makedirs(here, exist_ok=True)
        Image.fromarray(image).save(os.path.join(here, name))
        return {"file": f"pictures/{self.name}/{name}", "sha": sha}


def read(path: str) -> list[dict]:
    """A game's lines. A last line cut in the middle (a run that was killed) is left out."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


def games(folder: str) -> list[str]:
    """The game files of a run, or of every run in a folder."""
    if os.path.isfile(folder):
        return [folder]
    out = []
    for at, _, names in os.walk(folder):
        if os.path.basename(at) == "games":
            out += [os.path.join(at, n) for n in names if n.endswith(".jsonl")]
    return sorted(out)


def machine() -> str:
    return f"Python {platform.python_version()}, {platform.system()}"

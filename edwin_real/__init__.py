"""The real Kinova Gen3 lite arms around the printed grid: connect, read, move slowly, grip, look, play. Nothing moves without ``--go``.

Start with ``README.md``. ``python -m edwin_real --help`` lists the commands; without ``--seat`` or ``--ip`` they run on a stand-in arm.
"""

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")                 # MuJoCo only draws without a screen if it's told so before it's loaded


def home_folder() -> str:
    """Where this PC keeps the arm's place, the logs and the paths: ``EDWIN_REAL_HOME``, or ``~/edwin-real``. Never in
    the repo."""
    d = os.environ.get("EDWIN_REAL_HOME") or os.path.join(os.path.expanduser("~"), "edwin-real")
    os.makedirs(d, exist_ok=True)
    return d

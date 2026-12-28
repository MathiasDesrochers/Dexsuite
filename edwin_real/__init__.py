"""One real Kinova Gen3 lite: connect, read, move slowly, grip, stop. Nothing moves without ``--go``.

Start with ``README.md``. ``python -m edwin_real --help`` lists the commands; without ``--ip`` they run on a stand-in arm.
"""


def home_folder() -> str:
    """Where this PC keeps the arm's place, the logs and the paths: ``EDWIN_REAL_HOME``, or ``~/edwin-real``. Never in
    the repo."""
    import os

    d = os.environ.get("EDWIN_REAL_HOME") or os.path.join(os.path.expanduser("~"), "edwin-real")
    os.makedirs(d, exist_ok=True)
    return d

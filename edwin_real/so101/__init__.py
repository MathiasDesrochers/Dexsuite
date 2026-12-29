"""One real SO-101 (LeRobot's printed arm): connect, read, calibrate, move slowly, grip, stop. Nothing moves without
``--go``, and nothing but ``off`` ever lets the motors go: an SO-101 without its motors falls.

Start with ``README.md``. ``python -m edwin_real.so101 --help`` lists the commands; without ``--port`` they run on a
stand-in arm.
"""

_NAME = ["so101"]


def folder() -> str:
    """Where this PC keeps what belongs to each real arm: its angles, its place, its logs. Never in the repo."""
    import os

    from edwin_real import home_folder

    d = os.path.join(home_folder(), _NAME[0])
    os.makedirs(d, exist_ok=True)
    return d


def pretend(yes: bool = True):
    """The stand-in's files go in a folder of their own: it must never write a real arm's angles or place."""
    _NAME[0] = "so101-standin" if yes else "so101"

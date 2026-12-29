from contextlib import contextmanager

import pytest

from edwin_real.so101 import angles, model, pretend
from edwin_real.so101 import guards as G
from edwin_real.so101.driver import Arm
from edwin_real.so101.standin import FastClock, StandIn


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Every test has its own home folder: nothing of a real arm is ever read or written here."""
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path / "home"))
    pretend()
    return tmp_path / "home"


@pytest.fixture(scope="session")
def so101_body():
    return model.SelfCheck()


@pytest.fixture
def so101_guards(so101_body):
    return lambda **kw: G.Guards(**{"body": so101_body, **kw})


def known(s, arm=1, checked=True) -> angles.Angles:
    """What this PC would know of this stand-in: its motors' own calibration, its poses checked."""
    a = angles.from_motors(arm, {n: {k: s._get(j, k) for k in ("offset", "min_limit", "max_limit")}
                                 for j, n in enumerate(angles.NAMES)})
    if checked:
        a.poses = {str(k): "now" for k in angles.POSES}
    return a


@pytest.fixture
def rig(so101_guards, tmp_path):
    """A stand-in and the driver on it: ``with rig(go=True) as (standin, arm)``. ``known_as``: other angles than its own."""

    @contextmanager
    def f(q=model.HOME, go=True, on=True, said=None, guards=None, known_as=None, clock=None, **kw):
        c = clock or FastClock()
        say = ([] if said is None else said).append
        with StandIn(q=q, on=on, clock=c, **kw) as s:
            s.held = not on
            with Arm(s.port, known(s) if known_as is None else known_as(s), guards or so101_guards(), go=go, clock=c, say=say,
                     log=str(tmp_path / "log.jsonl")) as arm:
                yield s, arm

    return f

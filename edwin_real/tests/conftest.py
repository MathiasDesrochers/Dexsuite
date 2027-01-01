import gc
from contextlib import contextmanager

import pytest

from edwin_real import body, guards
from edwin_real.driver import Arm
from edwin_real.standin import StandIn


@pytest.fixture(autouse=True)
def tidy():
    """Python tidies up between two tests, not in the middle of a move: that takes 50 ms once many have run, half a second for a pretend arm that
    lives ten times faster than a real one."""
    gc.unfreeze()
    gc.collect()
    gc.freeze()


@pytest.fixture(scope="session")
def the_body():
    return body.SelfCheck(False)


@pytest.fixture
def make_guards(the_body):
    return lambda **kw: guards.Guards(**{"body": the_body, **kw})


@pytest.fixture
def arm_on(make_guards, tmp_path):
    """A stand-in and the driver on it: ``with arm_on(go=True) as (standin, arm)``."""

    @contextmanager
    def f(go=True, guards=None, said=None, **kw):
        kw.setdefault("rate", 10)
        say = ([] if said is None else said).append
        with StandIn(**kw) as s:
            with Arm(s.ip, ("somebody", "a word"), guards or make_guards(), go=go, port=s.port, say=say,
                     log=str(tmp_path / "log.jsonl"), undo_dir=str(tmp_path / "undo")) as arm:
                yield s, arm

    return f

"""Four arms at one address, each by its own cable: read, move, stop, unplug, and the three others don't notice."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def r(tmp_path_factory):
    if sys.platform != "linux" or subprocess.run(["unshare", "-Urnm", "true"], capture_output=True).returncode:
        pytest.skip("needs Linux, and user namespaces")
    root = os.path.dirname(os.path.dirname(HERE))
    env = dict(os.environ, EDWIN_REAL_HOME=str(tmp_path_factory.mktemp("home")), PYTHONPATH=root)
    p = subprocess.run(["unshare", "-Urnm", sys.executable, os.path.join(HERE, "four_arms.py")], env=env, capture_output=True,
                       text=True, timeout=120)
    got = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert got, p.stdout[-2000:] + p.stderr[-4000:]
    d = json.loads(got[0][7:])
    print(json.dumps(d, indent=1))
    return d


def test_each_is_found_by_its_serial_number(r):
    assert r["found"] and "another arm" in r["wrong_arm"] and r["back_on"] == "arm27"


def test_four_read_at_once(r):
    assert r["reads"] == [100] * 4 and r["slowest_ms"] < 400 and r["reading_sent_nothing"]


def test_one_moves_alone(r):
    assert r["moved"] == [0, pytest.approx(20, abs=0.5), 0, 0] and r["others_heard_nothing"]


def test_one_stops_and_the_other_goes_on(r):
    s = r["stopped"]
    assert 0 < s["third_went"] < 29 and s["fourth_went"] == pytest.approx(30, abs=0.5) and not s["fourth_was_told_to_stop"]


def test_one_cable_pulled(r):
    p = r["pulled"]
    assert p["times"] == 1 and p["it_stopped_alone_after_s"] < 1.5 and "done" in p["the_first"] and "done" not in p["we_say"]
    assert p["others_answer"] == [6, 6, 6]


def test_udp_too_and_through_a_firewall(r):
    assert r["udp"] and r["firewall"] is True


def test_the_doctor_says_who_sits_where(r):
    """The third is in fault: it was stopped with the emergency stop, and nobody cleared it."""
    assert r["doctor"] == ["OK Gen3 lite 1 AR-FOUR", "NO Gen3 lite 2 AR-THREE", "OK Gen3 lite 3 AR-TWO", "OK Gen3 lite 4 AR-ONE"]

"""Which camera is on which arm: each hand opens in turn, and only its own camera's picture changes much."""

from types import SimpleNamespace

import numpy as np
import pytest

from edwin_real import seats, whose
from edwin_real.webcam import CameraError


class Hand:
    link = True

    def __init__(self):
        self.grip, self.did = 1.0, []

    def read(self):
        return SimpleNamespace(grip=self.grip, faults=[])

    def gripper(self, to):
        self.grip = to
        self.did.append(to)


@pytest.fixture
def lab():
    """Three hands, three cameras mounted in another order, a noisy room. A camera sees its own fingers large, the hand across
    small. ``on``: {camera: the hand it's on}."""
    rng, hands = np.random.default_rng(0), {2: Hand(), 3: Hand(), 4: Hand()}
    on, silent, far = {"C": 4, "A": 2, "B": 3}, set(), 6
    room = {s: rng.integers(40, 200, (90, 160, 3)).repeat(4, axis=0).repeat(4, axis=1) for s in on}

    def shoot(f):
        if f.serial in silent:
            raise CameraError("it gives no picture")
        img = np.clip(room[f.serial] + rng.normal(0, 6, room[f.serial].shape), 0, 255)
        for n, h in hands.items():
            size, x = (120, 320) if on.get(f.serial) == n else (far, 60 + 100 * n)
            open_ = int((1 - h.grip) * size)
            for side in (-1, 1):
                a = x + side * (10 + open_)
                img[360 - 2 * size:, max(0, a - size // 2):a + size // 2] = 15
        return img.astype(np.uint8)

    found = [SimpleNamespace(serial=s, name="RealSense D435i") for s in on]
    return SimpleNamespace(hands=hands, on=on, silent=silent, shoot=shoot, found=found)


def test_each_camera_finds_its_arm(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    said = []
    got = whose.match(lab.hands, lab.found, lab.shoot, said.append)
    assert {n: f.serial for n, f in got.items()} == {4: "C", 2: "A", 3: "B"}, said
    assert all(h.did == [whose.AJAR, 1.0] for h in lab.hands.values()), "a hand stayed open, or moved when it wasn't its turn"
    assert len(whose.give_seats(got)) == 3 and seats.serial_at("camera", 4) == "C" and seats.serial_at("camera", 2) == "A"


def test_not_sure_is_said(lab):
    said = []
    lab.on["B"] = None                                      # nobody's hand: it lies on the table
    lab.silent.add("A")
    got = whose.match(lab.hands, lab.found, lab.shoot, said.append)
    assert {n: f.serial for n, f in got.items()} == {4: "C"}
    text = "\n".join(said)
    assert "no camera sees arm 3's fingers" in text and "no camera sees arm 2's fingers" in text and "it gives no picture" in text


def test_two_that_see_the_same_hand(lab):
    said = []
    lab.on.update(B=4)
    got = whose.match(lab.hands, lab.found, lab.shoot, said.append)
    assert 4 not in got and got[2].serial == "A" and any("two cameras see arm 4's fingers" in x for x in said)


def test_the_same_picture_hasnt_changed():
    a = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), np.uint8)
    assert whose.changed(a, a) == 0.0
    b = a.copy()
    b[:360] = 255 - b[:360] // 2
    assert 0.4 < whose.changed(a, b) <= 0.5

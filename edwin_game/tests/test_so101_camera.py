"""The SO-101 with its D435i on the printed bracket (``edwin_sim/so101_camera.py``): where it sits, what it adds to the
arm, and that the bare arm stays what it was. The parts with MuJoCo are skipped without it."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from edwin_game.board import stand_in
from edwin_sim import plancheck, so101
from edwin_sim import so101_camera as C
from edwin_sim.meshes import HERE as MESHES

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XML = os.path.join(ROOT, "dexsuite", "models", "manipulators", "so_101", "assets", "so101.xml")
SCENES = {"shape": 25, "tictactoe": 9, "tictactoe4": 16, "connect4": 7}


@pytest.fixture
def mj(monkeypatch):
    monkeypatch.setattr(so101, "model_path", lambda: XML)        # without importing DexSuite (it needs torch)
    return pytest.importorskip("mujoco")


def test_on_by_default_for_the_so101_only():
    assert C.on({}) and C.on(None) and C.on({"robot": "so_101"})
    assert not C.on({"arm_camera": False}) and not C.on({"robot": "gen3_lite"})
    assert stand_in("shape", {}).arm_camera and not stand_in("shape", {"arm_camera": False}).arm_camera


def test_the_real_arms_plan_with_the_bare_arm(mj):
    assert plancheck.PlanArm(1).camera is False and plancheck.PlanArm(1).model() == XML
    assert so101.Arm.camera is False


def test_the_lens_is_over_the_middle_between_the_fingers():
    T = C.lens_pose()
    assert np.allclose(T[:3, 3] * 1000, (-7.9, 38.1, -44.2), atol=0.1)            # the bracket's design
    assert np.allclose(-T[:3, 2], (0, -math.sin(math.radians(20)), -math.cos(math.radians(20))), atol=1e-9)
    # it looks at the fingertips: 104 mm down the fingers it is within 2 cm of their middle
    p = T[:3, 3] - T[:3, 2] * (0.104 + T[2, 3]) / math.cos(math.radians(20))
    assert abs(p[0] + 0.0079) < 1e-3 and abs(p[1]) < 0.02
    # the USB plug is on the other end of the camera
    assert C.PLUG_POS[0] > 0.045 and C.LENS_IN_CAMERA[0] < 0


def test_the_camera_is_all_the_model_gains(mj):
    bare, cam = (mj.MjModel.from_xml_path(p) for p in (XML, C.model_path()))
    names = lambda m: [m.body(i).name for i in range(m.nbody)]
    assert sorted(set(names(cam)) - set(names(bare))) == sorted(C.BODIES) and cam.nbody == bare.nbody + 2
    assert cam.nq == bare.nq and np.allclose(cam.jnt_range, bare.jnt_range) and cam.nu == bare.nu
    assert abs(cam.body_mass.sum() - bare.body_mass.sum() - 0.101) < 1e-6
    for n in names(bare):
        assert np.allclose(cam.body(n).mass, bare.body(n).mass) and np.allclose(cam.body(n).pos, bare.body(n).pos)
    solid = [cam.geom(i).name for i in range(cam.ngeom) if cam.body(cam.geom_bodyid[i]).name in C.BODIES and cam.geom_contype[i]]
    assert sorted(solid) == ["bracket_plate", "bracket_shelf", "d435i_box", "d435i_plug"]
    assert os.path.exists(os.path.join(MESHES, C.BRACKET_MESH))


def test_home_and_ready_are_clear_with_the_camera(mj):
    for a in (1, 2, 3, 4):
        arm = plancheck.PlanArm(a, camera=True)
        legs = [(arm.home, arm.unfold_q()), (arm.unfold_q(), arm.ready_q(0.0)), (arm.ready_q(-1.9), arm.ready_q(1.9))]
        for q0, q1 in legs:
            for f in np.linspace(0, 1, 15):
                assert arm.hits(q0 + (q1 - q0) * f) == []
        # half a turn from the bare arm's ready: there the camera is against the shoulder
        q = arm.ready_q(0.0)
        assert abs(q[4] - plancheck.PlanArm(a).ready_q(0.0)[4]) == pytest.approx(math.pi, abs=0.05)
        q[4] += math.pi
        assert any("own" in h for h in arm.hits(q))


def test_the_way_back_to_ready_is_clear_with_the_camera(mj):
    """From just above a cell the gripper mostly has to turn half round: beside a neighbour the straight joint move
    swings the camera into it, and the arm goes another way (or says that there is none)."""
    from edwin_sim import layout as L
    from edwin_sim import scenes
    t = plancheck.PlanTable("tictactoe", camera=True)
    arm = plancheck.PlanArm(1, camera=True)
    lp = scenes.held_point(so101.grasp_local_point(L.CUBE, L.CUBE))
    ways = straight_hits = 0
    for cell in ("A1", "C1", "B3"):
        for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            arm.target = arm.home.copy()
            g = scenes.plan_grasp(arm, np.r_[t.places[cell].xy, L.CUBE / 2], [yaw], lp, approach=0.06)
            if g is None:
                continue
            q0, q1 = g[1], arm.ready_q(g[1][0])
            straight_hits += any(arm.hits(q0 + (q1 - q0) * f) for f in np.linspace(0, 1, 40))
            qs = arm.way_back(lp, q0)
            if qs is None:
                continue
            ways += 1
            assert all(arm.hits(q) == [] for q in qs)
            assert np.allclose(qs[-1][1:5], arm.ready_q(qs[-1][0])[1:5], atol=1e-6)      # ready, at some pan
            assert max(np.abs(b[:5] - a[:5]).max() for a, b in zip([q0] + qs, qs)) < 0.06
    assert ways and straight_hits


@pytest.mark.parametrize("scene", SCENES)
def test_the_camera_has_its_own_reach_table(scene):
    with open(C.reach_path(scene)) as f:
        d = json.load(f)
    assert d["note"].startswith("planned, not driven")
    cam, bare = stand_in(scene, {}), stand_in(scene, {"arm_camera": False})
    board = [p for p, x in cam.places.items() if x.kind != "slot"]
    assert len(board) == SCENES[scene]
    for a in (1, 2, 3, 4):
        got = {p for p in board if cam.can_reach(a, p)}
        assert got <= {p for p in board if bare.can_reach(a, p)}, "the camera can't add reach"
        assert all(cam.can_reach(a, s) for s, x in cam.places.items() if x.owner == a)
    # every place is reached by someone
    assert all(any(cam.can_reach(a, p) for a in (1, 2, 3, 4)) for p in board)

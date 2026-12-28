import numpy as np
import pytest

from edwin_real import model as M


def test_frames_match_the_sims_model(the_body):
    """Our own arithmetic against MuJoCo's, on the same description of the arm."""
    import mujoco

    m, d = the_body.m, the_body.d
    hand = [i for i in range(m.nbody) if "gripper_base" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "")][0]
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-1, 1, 6) * M.LIMIT
        the_body.hits(q, 0.0)
        R, p = M.frames(q)
        assert np.abs(p[5] - d.xpos[hand]).max() < 2e-5
        assert np.abs(R[5] - d.xmat[hand].reshape(3, 3)).max() < 1e-4


def test_kinovas_own_poses():
    assert np.allclose(1000 * M.hand_point(M.HOME), [438.6, 193.5, 449.1], atol=0.2)
    assert (np.abs(M.HOME) < M.LIMIT).all() and (np.abs(M.RETRACT) < M.LIMIT).all()


def test_the_gripper_there_and_back():
    for w in np.linspace(0.002, 0.120, 13):
        assert M.width_for(M.grip_for(w)) == pytest.approx(w, abs=1e-4)
    with pytest.raises(ValueError):
        M.grip_for(0.13)

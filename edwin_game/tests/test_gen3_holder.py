"""The Gen3 lite's camera and collar: the real shapes are only drawn. The lens, the weights and what collides are the ones
of ``gen3lite_camera.json``, as before the meshes. MuJoCo only, no Genesis."""

import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from edwin_sim import gen3lite as G
from edwin_sim import meshes
from edwin_sim.gen3lite_camera import camera_on_gripper

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RED, BLUE = (0.8, 0.1, 0.1), (0.1, 0.2, 0.8)
# camera_link in edwin/main @ 43a2a5b, before the meshes: its centre of mass (m) and its inertia (kg m2)
BEFORE = {"middle": [0.033624321, 0.019123377, 0.021289321], "inertia": [0.000256393733, 0.000202854308, 8.3649292e-05]}


@pytest.fixture(scope="module")
def model():
    G_source, G.model_source = G.model_source, lambda: os.path.join(
        ROOT, "dexsuite", "models", "manipulators", "gen3_lite", "assets", "gen3_lite.xml")      # without DexSuite's imports
    G.model_path.cache_clear()
    yield lambda rgb=RED: mujoco.MjModel.from_xml_path(G.model_path(rgb))
    G.model_source = G_source
    G.model_path.cache_clear()


def on_camera(m, collide):
    link = m.body("camera_link").id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == link and bool(m.geom_contype[g] or m.geom_conaffinity[g]) == collide]


def corners(m, g):
    """The corners of a drawn mesh, in the gripper's frame."""
    k = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    return v @ G.quat_to_mat(m.geom_quat[g]).T + m.geom_pos[g]


def test_the_lens_hasnt_moved():
    c = camera_on_gripper()
    assert np.allclose(c["lens"], [0.0515, 0.0, 0.036])
    assert np.allclose(c["view"], [-np.sin(np.radians(18)), 0.0, np.cos(np.radians(18))])


def test_what_collides_and_weighs_is_the_camera_file(model):
    m, solids = model(), camera_on_gripper()["solids"]
    geoms = on_camera(m, collide=True)
    assert [m.geom(g).name for g in geoms] == [s["name"] for s in solids]
    for g, s in zip(geoms, solids):
        r = np.asarray(s["size"]) / 2 if s["shape"] == "box" else [s["size"][0], s["size"][1] / 2, 0.0]
        assert np.allclose(m.geom_size[g], r, atol=1e-7) and np.allclose(m.geom_pos[g], s["pos"], atol=1e-7), s["name"]
        assert m.geom_group[g] == 3, "a colliding shape would be drawn"
    link = m.body("camera_link").id
    assert m.body_mass[link] == pytest.approx(0.154, abs=1e-9)
    assert np.allclose(m.body_ipos[link], BEFORE["middle"], atol=1e-7)
    assert np.allclose(m.body_inertia[link], BEFORE["inertia"], rtol=1e-6)
    assert sum(m.body_mass) == pytest.approx(5.39073, abs=1e-5)


def test_what_is_drawn_is_the_real_one_in_its_place(model):
    m, c = model(), camera_on_gripper()
    drawn = {m.geom(g).name.removesuffix(" seen"): g for g in on_camera(m, collide=False)}
    assert set(drawn) == {*meshes.D435I, *meshes.COLLAR}
    assert all(m.geom_group[g] == 2 for g in drawn.values())
    # the front window is at the lens and faces where the lens looks
    ahead = (corners(m, drawn["d435i_glass"]) - c["lens"]) @ c["view"]
    assert ahead.max() == pytest.approx(0.0, abs=1e-5)
    # the colour lens is the drawn lens nearest the gripper's middle, right on the camera file's
    lens = corners(m, drawn["d435i_lenses"])
    near = lens[lens[:, 1] < 0.006]
    assert np.allclose((near.min(0) + near.max(0))[1] / 2, 0.0, atol=2e-4)
    # the drawn camera, plug and collar stay inside the shapes that collide, to half a millimetre
    solids = {s["name"]: s for s in c["solids"]}

    def outside(p, s):
        q = (p - s["pos"]) @ s["R"]
        if s["shape"] == "box":
            return np.max(np.abs(q) - np.asarray(s["size"]) / 2, axis=1)
        return np.maximum(np.hypot(q[:, 0], q[:, 1]) - s["size"][0], np.abs(q[:, 2]) - s["size"][1] / 2)

    for names, inside in ((("d435i_body", "d435i_glass"), ["camera"]), (("d435i_plug",), ["camera_plug"]),
                          (("collar_front", "collar_back"), [n for n in solids if n.startswith("collar")])):
        for n in names:
            p = corners(m, drawn[n])
            assert np.min([outside(p, solids[k]) for k in inside], axis=0).max() < 5e-4, n


def test_the_collar_tells_whose_arm_it_is(model):
    for rgb in (RED, BLUE):
        m = model(rgb)
        for n, own in {**meshes.COLLAR, **meshes.D435I}.items():
            assert np.allclose(m.geom(n + " seen").rgba[:3], rgb if own is None else own, atol=1e-6), n

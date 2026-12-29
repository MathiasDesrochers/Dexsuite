"""Genesis set-up shared by every edwin_sim script: init on the CPU backend, a scene, stepping, rendering."""

from __future__ import annotations

import os

import numpy as np

_INIT = {"done": False}

DT = 0.01          # s, one step (Genesis rigid solver, Newton)
SUBSTEPS = 4       # 2.5 ms substeps: contacts stay stiff when a jaw squeezes a light piece
TIMECONST = 0.005  # s, contact resolve time (MuJoCo's timeconst): 2 substeps, the stiffest Genesis allows
NOSLIP = 0         # Genesis' experimental no-slip pass (0 = off)

# The light (S5c). The four seats must be copies of each other, so the light is too: one lamp straight above, soft
# (a strong even light with it), so the only shadows are right under things. A slanted lamp put a different shadow over
# the board for each seat. The renderer takes at most 4 lights, and only those given here, before the build.
LAMP_DIRS = ((0.0, 0.0, -1.0),)
LAMP = 2.8
AMBIENT = 0.55
BACKGROUND = (0.90, 0.91, 0.93)


def init_genesis(backend: str = "cpu", seed: int = 0, precision: str = "32"):
    import genesis as gs

    if not _INIT["done"]:
        os.environ.pop("DISPLAY", None)
        gs.init(backend=gs.cpu if backend == "cpu" else gs.gpu, logging_level="warning", seed=seed,
                precision=precision, theme="dark")
        _INIT["done"] = True
    return gs


class World:
    """A Genesis scene plus a step counter and the recording hooks."""

    def __init__(self, dt: float | None = None, substeps: int | None = None, backend: str = "cpu", seed: int = 0,
                 timeconst: float | None = None, noslip: int | None = None, precision: str = "32", **rigid):
        """``precision`` (one for the whole process) and ``rigid`` (more of Genesis' RigidOptions): what a scene asks for
        (``scenes.world_options``)."""
        import edwin_sim.world as _w

        dt = _w.DT if dt is None else dt
        substeps = _w.SUBSTEPS if substeps is None else substeps
        timeconst = _w.TIMECONST if timeconst is None else timeconst
        noslip = _w.NOSLIP if noslip is None else noslip
        gs = init_genesis(backend, seed, precision)
        if rigid.get("box_box_detection"):
            from edwin_sim.boxbox import install

            install()
        self.gs = gs
        self.dt, self.timeconst = dt, timeconst
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=dt, substeps=substeps),
            rigid_options=gs.options.RigidOptions(
                # An arm's links don't collide with each other: Genesis wraps each link in its convex hull, and the
                # hulls overlap in folded poses the real arm reaches (and jam it). Arms still collide with each
                # other, the risers, the table and the pieces.
                enable_self_collision=False,
                enable_adjacent_collision=False,
                max_collision_pairs=400,
                constraint_timeconst=timeconst,
                noslip_iterations=noslip,
                **rigid,
            ),
            vis_options=gs.options.VisOptions(
                show_world_frame=False,
                background_color=_w.BACKGROUND,
                ambient_light=(_w.AMBIENT,) * 3,
                lights=[{"type": "directional", "dir": d, "color": (1.0, 1.0, 1.0), "intensity": _w.LAMP}
                        for d in _w.LAMP_DIRS],
                shadow=True,
                plane_reflection=False,
            ),
            show_viewer=False,
            renderer=gs.renderers.Rasterizer(),
        )
        self.t = 0
        self.recorders: list = []   # callables run every step (clip recording)
        self.watchers: list = []    # callables run every step (failure watch)
        self.names: dict = {}       # entity idx -> name ("table", "riser 2", "arm 3", a piece id), for contact reports

    def touching(self, ent) -> list:
        """What ``ent`` touches after the last step, as 'its link - the other thing (its link)' lines."""
        ct = ent.get_contacts()
        links = self.scene.rigid_solver.links
        out = set()
        for la, lb in zip(ct["link_a"].cpu().numpy().reshape(-1), ct["link_b"].cpu().numpy().reshape(-1)):
            A, B = links[int(la)], links[int(lb)]
            mine, other = (A, B) if A.entity.idx == ent.idx else (B, A)
            oname = self.names.get(other.entity.idx, f"entity {other.entity.idx}")
            if oname.startswith("arm "):
                oname += f" ({other.name})"
            out.add(f"{mine.name} - {oname}")
        return sorted(out)

    def step(self, n: int = 1):
        for _ in range(n):
            self.scene.step()
            self.t += 1
            for f in self.recorders:
                f(self.t)
            for f in self.watchers:
                f(self.t)

    @staticmethod
    def to_np(x) -> np.ndarray:
        return x.cpu().numpy().astype(np.float64).reshape(-1) if hasattr(x, "cpu") else np.asarray(x, float)

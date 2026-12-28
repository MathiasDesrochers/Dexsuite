"""Genesis 0.4.3's box-box contacts, with the last check of MuJoCo's own version put back.

Genesis' ``func_box_box_contact`` is a port of MuJoCo's ``engine_collision_box.c``. MuJoCo then drops the contact points
that lie outside the boxes (``mjc_BoxBox``); the port doesn't. Without it, a box resting flat inside a larger face, or
rocking a little on another box, now and then gets a contact out at the larger face's corner with a "penetration" as long
as the way there (0.5 m on our table): the box is shot away. Seen on the Jenga tower: a bottom block launched at 35 m/s.

``install()`` before a scene is built: the solver then uses the corrected function. The installed library isn't changed.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile

SLACK = 5e-4        # m: a contact point may be this far outside a box
NAME = "genesis.engine.solvers.rigid.collider.box_contact_checked"

_OLD = "                        # Filter out redundant contact points\n                        is_valid = True\n"
_NEW = """                        # Filter out redundant contact points
                        is_valid = True
                        if (qd.abs(mat1.transpose() @ (contact_pos - pos1)) > size1 + SLACK).any():
                            is_valid = False
                        if (qd.abs(mat2.transpose() @ (contact_pos - pos2)) > size2 + SLACK).any():
                            is_valid = False
"""


def _shift(s, n):
    return "".join(line[n:] if line.strip() else line for line in s.splitlines(True))


def install():
    """The checked box-box function in the place of Genesis' own. Safe to call again."""
    from genesis.engine.solvers.rigid.collider import box_contact, narrowphase

    if NAME in sys.modules:
        narrowphase.func_box_box_contact = sys.modules[NAME].func_box_box_contact
        return
    with open(box_contact.__file__) as f:
        src = f.read()
    # the same few lines twice: face contacts (4 spaces less) and edge contacts
    n = src.count(_OLD), src.count(_shift(_OLD, 4)) - src.count(_OLD)
    if n[0] != 1 or src.count(_shift(_OLD, 4)) < 1:
        raise RuntimeError(f"box_contact.py is not the one this was written for (Genesis 0.4.3): {n}")
    src = src.replace(_OLD, _NEW)
    old2 = "\n" + _shift(_OLD, 4)
    if src.count(old2) != 1:
        raise RuntimeError(f"box_contact.py is not the one this was written for (Genesis 0.4.3): {src.count(old2)} face parts")
    src = src.replace(old2, "\n" + _shift(_NEW, 4))
    src = src.replace("@qd.func\ndef func_box_box_contact(", f"SLACK = {SLACK}\n\n\n@qd.func\ndef func_box_box_contact(")
    d = os.path.join(tempfile.gettempdir(), f"edwin_sim_{os.getuid() if hasattr(os, 'getuid') else 'u'}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "box_contact_checked.py")
    tmp = path + f".{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(src)
    os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(NAME, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = mod
    spec.loader.exec_module(mod)
    narrowphase.func_box_box_contact = mod.func_box_box_contact

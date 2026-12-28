"""Genesis 0.4.3's box-box contacts, with the last check of MuJoCo's own version put back.

Genesis' ``func_box_box_contact`` is a port of MuJoCo's ``engine_collision_box.c``. MuJoCo then drops the contact points
that lie outside the boxes (``mjc_BoxBox``); the port doesn't. Without it, a box resting flat inside a larger face, or
rocking a little on another box, now and then gets a contact out at the larger face's corner with a "penetration" as long
as the way there (0.5 m on our table): the box is shot away. Seen on the Jenga tower: a bottom block launched at 35 m/s.

``install()`` before a scene is built: the solver then uses the corrected function. The installed library isn't changed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile

SLACK = 5e-4        # m: a contact point may be this far outside a box
PACKAGE = "genesis.engine.solvers.rigid.collider"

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


def _swap(src, old, new, what):
    if src.count(old) != 1:
        raise RuntimeError(f"Genesis' {what} is not the one this was written for (0.4.3): found {src.count(old)} times: {old[:60]!r}")
    return src.replace(old, new)


def _load(name, src):
    """``src`` as the module ``name`` of Genesis' collider package, from a file of its own: Genesis finds its compiled code
    again by the file and the text of a function, not by the text of what it calls."""
    d = os.path.join(tempfile.gettempdir(), f"edwin_sim_{os.getuid() if hasattr(os, 'getuid') else 'u'}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.py")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def install():
    """The checked box-box function, and the pass that calls it, in the place of Genesis' own. Safe to call again."""
    from genesis.engine.solvers.rigid.collider import box_contact, collider, narrowphase

    if f"{PACKAGE}.narrowphase_checked" in sys.modules:
        return
    with open(box_contact.__file__) as f:
        src = f.read()
    # the same few lines twice: the contacts of an edge with an edge, then (4 spaces less) of a face
    src = _swap(src, _OLD, _NEW, "box_contact.py")
    src = _swap(src, "\n" + _shift(_OLD, 4), "\n" + _shift(_NEW, 4), "box_contact.py")
    src = _swap(src, "@qd.func\ndef func_box_box_contact(", f"SLACK = {SLACK}\n\n\n@qd.func\ndef func_box_box_contact(", "box_contact.py")
    _load("box_contact_checked", src)
    with open(narrowphase.__file__) as f:
        src = f.read()
    mod = _load("narrowphase_checked", _swap(src, "from .box_contact import", "from .box_contact_checked import", "narrowphase.py"))
    collider.func_narrow_phase_convex_specializations = mod.func_narrow_phase_convex_specializations

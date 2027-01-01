"""One picture, to look at: of a seat (``look 3``, ``look table``), or of every camera plugged in (``look all``), each with
its seat, serial number and socket written over it: which one is which?

If the cameras' own program is running (``python -m edwin_real cameras``) it's asked; else the camera is opened here, and
closed. Pictures go in ``pictures/`` in the home folder. They show the lab: never in the repo.
"""

from __future__ import annotations

import os
import time

import numpy as np

from edwin_real import camfind, home_folder
from edwin_real.cameras import ARM_MODE, PORT, WIDE_MODE, Cameras, Remote
from edwin_real.webcam import Busy, CameraError, Webcam

FIRST = 4.0                      # s a camera may take to its first picture
WARM_ALL = 25                    # frames before the picture of ``look all``: the camera's own light settles


def folder() -> str:
    d = os.path.join(home_folder(), "pictures")
    os.makedirs(d, exist_ok=True)
    return d


def keep(rgb: np.ndarray, name: str) -> str:
    from PIL import Image

    p = os.path.join(folder(), f"{time.strftime('%Y%m%d-%H%M%S')}_{name}.jpg")
    Image.fromarray(rgb).save(p, quality=92)
    return p


def one(seat, pretend: bool = False, address: str | None = None, keep_it: bool = True, name: str = "") -> tuple:
    """(the shot, where it's kept). ``name``: what it shows, for the file's name."""
    there = Remote(address or f"http://127.0.0.1:{PORT}")
    if address or (not pretend and there.alive()):
        shot = there.take(seat)
    else:
        with Cameras([seat], pretend=pretend, say=lambda *_: None) as c:
            shot = c.take(seat, wait=8)
    return shot, keep(shot.rgb, "_".join(x for x in (f"camera_{seat}", name) if x)) if keep_it else None


def first(f: camfind.Found, frames: int = 1, wait: float = FIRST) -> np.ndarray | None:
    """This camera's picture number ``frames``, whoever's it is; None: it stayed silent. Raises ``CameraError``."""
    size, fps, kind = ARM_MODE if f.realsense else WIDE_MODE
    end, got = time.monotonic() + wait, None
    with Webcam(f.dev, size, fps, kind) as c:
        n = 0
        while n < frames and time.monotonic() < end:
            x = c.frame(0.5)
            if x:
                got, n = x, n + 1
    return None if got is None else got.rgb()


def everyone(found=None, say=print, shoot=first) -> str:
    """One picture of each camera plugged in, one after the other, on one sheet."""
    server = Remote().alive()
    tiles = []
    for f in camfind.find() if found is None else found:
        rgb, why = None, "it gave no picture"
        try:
            if server and f.seat is not None and str(f.seat) in server["cameras"]:
                rgb = Remote().take(f.seat).rgb
            else:
                rgb = shoot(f, WARM_ALL)
        except Busy:
            why = "another program is using it"
        except CameraError as e:
            why = str(e)
        who = "no seat yet" if f.seat is None else "the table" if f.seat == "table" else f"arm {f.seat}"
        text = f"{who}: {f.name}   {f.serial}", f"socket {f.socket}, {'slow link' if f.slow else f'{f.speed} Mb/s'}"
        say(f"{text[0]}, {text[1]}" + ("" if rgb is not None else f": {why}"))
        tiles.append(tile(rgb, *text, why))
    if not tiles:
        raise CameraError("no camera is plugged in")
    h, w = tiles[0].shape[:2]
    out = np.full(((len(tiles) + 1) // 2 * (h + 6) - 6, 2 * w + 6, 3), 70, np.uint8)
    for i, t in enumerate(tiles):
        y, x = i // 2 * (h + 6), i % 2 * (w + 6)
        out[y:y + h, x:x + w] = t
    return keep(out, "all_cameras")


def tile(rgb, title: str, small: str, why: str, wide: int = 800) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    high = wide * 9 // 16
    out = Image.new("RGB", (wide, high + 62), (15, 15, 15))
    d = ImageDraw.Draw(out)
    font = lambda n: ImageFont.load_default(n)                                                             # noqa: E731
    d.text((10, 4), title, fill=(255, 220, 60), font=font(26))
    d.text((10, 36), small, fill=(220, 220, 220), font=font(18))
    if rgb is None:
        d.text((10, 62 + high // 2), why, fill=(255, 110, 90), font=font(24))
    else:
        out.paste(Image.fromarray(rgb).resize((wide, high)), (0, 62))
    return np.asarray(out)

"""A table whose pictures are flat patches of colour: quick, no MuJoCo, true to where things are."""

import math

import numpy as np
from PIL import Image, ImageDraw

from fourarms import board as B
from fourarms.tables import Camera, Picture, TextTable


def camera(seat: int, w=640, h=360) -> Camera:
    x, y, _ = B.BASES[seat]
    eye = np.array([x, y, 0.0]) * 330 / B.FROM_MIDDLE + np.array([0, 0, 520.0])
    z = -eye / np.linalg.norm(eye)
    right = np.cross(z, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(z, right), z])
    f = h / 2 / math.tan(math.radians(25))
    return Camera(np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), R, -R @ eye)


class Flat(TextTable):
    def picture(self, seat: int) -> Picture:
        c = camera(seat)
        im = Image.new("RGB", (640, 360), (225, 160, 80))
        d = ImageDraw.Draw(im)
        for cube, p in sorted(self.where().items()):
            x, y = B.POCKETS[p]
            top = np.array([[x + i * 17.5, y + j * 17.5, 35] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)
            d.polygon([tuple(q) for q in np.asarray(c.pixels(top))], fill=(240, 124, 20) if B.colour(cube) == "orange" else (43, 99, 200))
        return Picture(np.asarray(im), c)

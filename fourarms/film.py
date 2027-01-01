"""A film of a logged game: its choices played again with arms that move, and in a corner what the deciding LLM sees.

Any game can be filmed, also one played with words alone. Made with ffmpeg if this computer has it (.mp4), otherwise as a moving picture any
browser opens (.webp).
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess

import numpy as np

from fourarms import board as B
from fourarms import views
from fourarms.log import read
from fourarms.rules import PLACED, TAKEN
from fourarms.tables import Camera

WIDE, HIGH = 1280, 720
TAGS = {2: (0, -570), 4: (-440, 165), 3: (165, 440), 1: (570, 0)}       # mm: where an arm's number is written
TINTS = {"orange": (240, 130, 40), "blue": (60, 120, 230)}


class Reel:
    """Frames in, a film out."""

    def __init__(self, path: str, fps: int = 25):
        self.tool = shutil.which("ffmpeg")
        self.path = os.path.splitext(path)[0] + (".mp4" if self.tool else ".webp")
        self.fps, self.n, self.kept = fps, 0, []
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        if self.tool:
            self.to = subprocess.Popen([self.tool, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDE}x{HIGH}", "-r", str(fps), "-i", "-", "-an",
                                        "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    def add(self, image, times: int = 1) -> None:
        for _ in range(times):
            self.n += 1
            if self.tool:
                self.to.stdin.write(np.asarray(image, np.uint8).tobytes())
            elif self.n % 2:                                 # half the frames, at three quarters of the size
                b = io.BytesIO()
                image.resize((WIDE * 3 // 4, HIGH * 3 // 4)).save(b, "JPEG", quality=85)
                self.kept.append(b.getvalue())

    def close(self) -> str:
        from PIL import Image

        if self.tool:
            self.to.stdin.close()
            if self.to.wait():
                raise SystemExit("ffmpeg didn't make the film")
        elif self.kept:
            first, *rest = self.kept
            Image.open(io.BytesIO(first)).save(self.path, save_all=True, append_images=(Image.open(io.BytesIO(x)) for x in rest), duration=2000 // self.fps, loop=0, quality=60, method=2)
        return self.path


class Scene:
    """What a frame shows around the arms: the corner, the numbers of the arms, the line of words."""

    def __init__(self, world, reel: Reel):
        self.w, self.reel = world, reel
        self.corner, self.who, self.said, self.count = None, None, "", ""

    def frame(self, world=None):
        from PIL import Image, ImageDraw

        im = Image.fromarray(self.w.photo("film"))
        d = ImageDraw.Draw(im, "RGBA")
        R, t, K = self.w.eye("film")
        for s in B.SEATS:
            u, v = Camera(K, R, t).pixels([(*TAGS[s], 0)])[0]
            r = 21 if s == self.who else 15
            d.ellipse((u - r, v - r, u + r, v + r), fill=(*TINTS[B.COLOUR[s]], 255), outline=(255, 255, 255, 255), width=4 if s == self.who else 1)
            d.text((u, v), str(s), font=views.font(1.25 * r), fill=(255, 255, 255, 255), anchor="mm")
        if self.corner is not None:
            w, h = self.corner.size
            x, y = WIDE - w - 16, 44
            d.rectangle((x - 3, y - 31, x + w + 2, y + h + 2), fill=(*TINTS[B.COLOUR[self.sees]], 255))
            d.text((x + 6, y - 15), f"what arm {self.sees} gets to see", font=views.font(18), fill=(255, 255, 255, 255), anchor="lm")
            im.paste(self.corner, (x, y))
        side, x, y = 250, WIDE - 266, HIGH - 54 - 266
        d.rectangle((x - 3, y - 31, x + side + 2, y + side + 2), fill=(20, 22, 26, 255))
        d.text((x + 6, y - 15), "from above", font=views.font(18), fill=(255, 255, 255, 255), anchor="lm")
        above = Image.fromarray(self.w.photo("film top")[:, (WIDE - HIGH) // 2:(WIDE + HIGH) // 2])
        im.paste(above.resize((side, side), Image.BILINEAR, reducing_gap=2.0), (x, y))
        d.rectangle((0, HIGH - 54, WIDE, HIGH), fill=(20, 22, 26, 215))
        d.text((22, HIGH - 27), self.said, font=views.font(25), fill=(255, 255, 255, 255), anchor="lm")
        d.text((WIDE - 22, HIGH - 27), self.count, font=views.font(22), fill=(205, 208, 214, 255), anchor="rm")
        return im

    def each(self, world) -> None:
        self.reel.add(self.frame())

    def hold(self, seconds: float) -> None:
        self.reel.add(self.frame(), max(1, round(seconds * self.reel.fps)))

    def shows(self, seat: int, image) -> None:
        from PIL import Image

        self.sees, self.corner = seat, None
        if image is not None:
            self.corner = Image.fromarray(image)
            self.corner.thumbnail((400, 300), Image.LANCZOS)


def film(path: str, out: str, speed: float = 8.0, turns: int = 0, say=print) -> tuple[str, dict]:
    """Films the game logged at ``path``: (the film's file, {cube: its pocket} at the end). ``speed``: how many times faster than the arms.
    ``turns``: only that many."""
    from fourarms.moving import MovingTable

    rows = read(path)
    head, end, all_turns = rows[0], rows[-1], [r for r in rows if r["kind"] == "turn"]
    s = head["settings"]
    table = MovingTable(head["game"], s["plates"], s["arm1"] == "helped")
    scene = Scene(table.world, Reel(out))
    table.world.each, table.world.every = scene.each, speed / scene.reel.fps
    run = lambda f, *a: table.do(f, *a)
    connect5, cubes, tries = head["game"] == "connect5", {}, 0
    todo = all_turns[:turns or None]
    groups = [[t] for t in todo] if connect5 else [todo[i:i + 4] for i in range(0, len(todo), 4)]

    def corner(t):
        seat = t["seat"]
        scene.who, scene.said = seat, f"arm {seat} looks" if s["view"] != "blind" else f"arm {seat} decides blind"
        picture = None if s["view"] == "blind" else table.picture(seat)
        run(scene.shows, seat, None if picture is None else views.dress(picture, seat, head["masks"][str(seat)], head["game"], s["cells"], s["labels"] == "on"))
        return picture

    plate = lambda p: B.SIGNS[p] if s["plates"] == "signs" else "plate " + p
    try:
        for g in groups:
            scene.count = f"try {tries + 1} of {s['tries']}" if connect5 else f"round {g[0].get('round', 1)} of {s['rounds']}"
            for t in g:
                corner(t)
                if not connect5:
                    run(scene.hold, 0.6)
            if not connect5:
                scene.corner, scene.who = None, None
                scene.said = "all at once:  " + ",  ".join(f"arm {t['seat']} " + (plate(t["choice"]) if t["choice"] else "no valid answer") for t in g)
                run(scene.hold, 2.5)
            for t in g:
                tries += 1
                seat, choice = t["seat"], t["choice"]
                scene.who = seat
                if connect5:
                    its = t["answer"] and ", ".join(f"{k} {v}" for k, v in t["answer"].items())
                    scene.said = f"arm {seat}: no valid answer, its turn is lost" if choice is None else f"arm {seat}: {its}" + (" has a cube already, its turn is lost" if t["outcome"] == TAKEN else "")
                    run(scene.hold, 1.4 if t["outcome"] == PLACED else 2.4)
                m = t.get("moved")
                if not (isinstance(m, dict) and "end" in m):
                    continue
                helps = s["arm1"] == "helped" and seat == 1
                scene.said = (f"arm {seat}: {its}" if connect5 else f"arm {seat} goes to the {plate(choice)}") + (f". Arm {B.helper(m['end'])} moves its cube" if helps else "")
                done = table.move(cubes[seat], m["end"]) if seat in cubes and not connect5 else table.put(seat, m["end"])
                cubes[seat] = done.cube
                if helps:
                    scene.said = scene.said.replace(f"Arm {B.helper(m['end'])}", f"Arm {done.arm}")
            say(f"turn {g[-1]['n']} of {len(all_turns)}")
        if len(todo) == len(all_turns):
            scene.corner, scene.who = None, None
            table.do(table.world.back)
            if end["status"] == "stopped":
                scene.said = "stopped: a person was needed"
            elif connect5:
                scene.said = f"a line of five, {end['tries']} tries" if end["success"] else f"no line in {end['tries']} tries"
            else:
                scene.said = f"they met in round {end['rounds']}" if end["success"] else f"they never met in {end['rounds']} rounds"
            scene.count = ""
            run(scene.hold, 3.0)
    finally:
        made = scene.reel.close()
        table.close()
    return made, table.where()


__all__ = ["film"]

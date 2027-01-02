"""The five cameras of the table: "give me arm 3's picture now".

    with Cameras() as cams:                     # the real ones; Cameras(pretend=True) for pretend ones
        shot = cams.take(3)                     # shot.rgb: a picture whose light was gathered after this call
        cams.take("table")

    python -m edwin_real look 3                 # one picture, kept as a file
    python -m edwin_real cameras                # stays on, and answers other programs and other PCs (``Remote``)

- **One small program per camera.** A camera that hangs can only hang its own; the four others don't notice.
- **They open one after the other,** each once the one before has given its first picture, then stay on.
- **Silent for a second: restarted, that one alone.** Whoever waits for its picture gets it from the new start.
- **The same exposure, gain and white balance held on the four arms' cameras** (``light.json`` in the home folder), so that
  the four seats' pictures compare. The wide camera sets its own.
- **One at a time** (``one=True``): a camera is on only while its picture is taken. Slower (about 1.5 s a picture), and it
  works even when the cables or the hub can't carry two at once.

Only this PC can ask (127.0.0.1). From another PC, through ssh: ``ssh -L 8791:127.0.0.1:8791 <the cameras' PC>``.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import itertools
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from edwin_real import home_folder
from edwin_real.webcam import CameraError

SEATS = (1, 2, 3, 4, "table")
PORT = 8791
ARM_MODE = ((1280, 720), 15, "YUYV")
WIDE_MODE = ((1920, 1080), 30, "MJPG")
FILM_FPS = 15
SILENT = 1.0                 # s without a frame: the camera is started again
START_WAIT = 6.0             # s a camera may take to give its first frame
LATE = 0.15                  # s: a frame reaches the PC up to two frames after its light was gathered (15 frames/s)
WARM = 5                     # the first frames after a start aren't used: the camera is still settling
TAKE_WAIT = 20.0             # s somebody waits for a picture, restarts included
FILM_FLOOR = 18e9            # bytes of disk the films leave free
LIGHT = {"exposure": 166, "gain": 64, "white_balance": 4600}        # the camera's own starting values: 1/60 s


def late(fps: float) -> float:
    """The same for a camera that gives fewer frames a second."""
    return LATE if fps >= 14 else 2.2 / fps


@dataclass
class Shot:
    rgb: np.ndarray
    seat: object
    asked: float                 # time.time, when it was asked
    began: float                 # time.time, when the frame's first bytes came, less LATE: its light is newer than this
    info: dict = field(default_factory=dict)


# ====================================================================== one camera's own program
def _work(conn, spec: dict):
    """Runs in its own process. Says ("on", light), ("beat", t, frames, missing) at each frame, ("shot", id, ...), or
    ("no", why) and ends. Ends when the other side does."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)                 # Ctrl+C is for whoever started us: they close us
    cam = film = None
    try:
        size, fps, fourcc = spec["mode"]
        if spec.get("pretend"):
            from edwin_real.pretendcam import PretendCam

            cam = PretendCam(spec["seat"], size, fps)
        else:
            from edwin_real.webcam import Webcam

            cam = Webcam(spec["dev"], size, fps, fourcc)
        conn.send(("on", cam.lock(spec["light"]) if spec.get("light") else {}))
        asks, n, missing, last, gaps = [], 0, 0, None, deque(maxlen=3)
        while True:
            while conn.poll(0):
                m = conn.recv()
                if m[0] == "take":
                    asks.append(m[1:])
                elif m[0] == "light":
                    conn.send(("on", cam.lock(m[1])))
                elif m[0] == "show":
                    cam.show(m[1])
                elif m[0] == "photo":
                    cam.photo(*m[1:])
                elif m[0] == "break":
                    cam.fault = m[1]
                elif m[0] == "film":
                    if film:
                        film.close()
                    film = Film(m[1], size, fps, m[2]) if m[1] else None
                elif m[0] == "end":
                    return
            f = cam.frame(0.2)
            if f is None:
                continue
            n += 1
            if last is not None:
                gap = f.t - last
                # a camera that sets its own light slows down in the dark: its pace is what it was just before
                usual = 1 / fps if spec.get("light") or len(gaps) < gaps.maxlen else max(1 / fps, statistics.median(gaps))
                if gap > 1.6 * usual:
                    missing += max(1, round(gap / usual) - 1)
                gaps.append(gap)
            last = f.t
            conn.send(("beat", f.t, n, missing, film.lost if film else 0))
            if film:
                film.add(f)
            ready = [a for a in asks if n > WARM and f.t - late(fps) >= a[1]]
            for a in ready:
                conn.send(("shot", a[0], f.t, f.n, f.fourcc, f.size, f.raw))
                asks.remove(a)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception as e:                                       # its last words: the keeper decides what to do
        with contextlib.suppress(OSError):
            conn.send(("no", str(e) if isinstance(e, CameraError) else f"{type(e).__name__}: {e}"))
    finally:
        if film:
            film.close()
        if cam:
            cam.close()


class _Program:
    """``_work`` in a Python of its own. Not by ``multiprocessing``, which would run the caller's own main program again in
    each one. It hears no Ctrl+C, and ends when its end of the pipe closes."""

    def __init__(self, spec: dict):
        self.here, there = mp.Pipe()
        if os.name != "posix":
            self.p = mp.get_context("spawn").Process(target=_work, args=(there, spec), daemon=True)
            self.p.start()
            self.alive, self.wait = self.p.is_alive, self.p.join
        else:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (root, os.environ.get("PYTHONPATH")) if x))
            self.p = subprocess.Popen([sys.executable, "-c", "from edwin_real.cameras import _child; _child()", str(there.fileno())],
                                      pass_fds=(there.fileno(),), env=env, stdin=subprocess.DEVNULL, start_new_session=True)
            self.here.send(spec)
            self.alive, self.wait = lambda: self.p.poll() is None, self._wait
        self.pid = self.p.pid
        there.close()

    def _wait(self, s: float):
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.p.wait(s)

    def end(self, wait: float):
        with contextlib.suppress(OSError):
            self.here.send(("end",))
        self.wait(wait)
        if self.alive():
            self.p.kill()
            self.wait(2)
        self.here.close()


def _child():
    from multiprocessing.connection import Connection

    conn = Connection(int(sys.argv[1]))
    _work(conn, conn.recv())


class Film:
    """A camera's film, made in a thread of its own: a slow PC loses film, never pictures. ``<path>.mp4``, and
    ``<path>.times``: each frame's time of the day, one per line, to line up with the game's log."""

    def __init__(self, path: str, size, fps: int, keep: int = 0):
        """``keep`` > 0: a new part every 5 minutes, and only the last ``keep`` parts stay (a long test)."""
        self.path, self.size, self.keep = path, size, keep
        self.every = max(1, round(fps / FILM_FPS))
        self.k = self.lost = 0
        self.q: queue.Queue = queue.Queue(12)
        self.why = ""
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def add(self, f):
        self.k += 1
        if self.k % self.every or self.why:
            return
        try:
            self.q.put_nowait((f, time.time() - (time.monotonic() - f.t)))
        except queue.Full:
            self.lost += 1

    def _run(self):
        try:
            self._film()
        except Exception as e:
            self.why = f"{type(e).__name__}: {e}"

    def _film(self):
        import av

        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        out = times = dec = None
        parts: list = []
        t0 = 0.0
        while True:
            x = self.q.get()
            if x is None or (out and self.keep and x[0].t - t0 > 300):
                if out:
                    for p in s.encode():
                        out.mux(p)
                    out.close()
                    times.close()
                    out = None
                if x is None:
                    return
            f, wall = x
            if out is None:
                if shutil.disk_usage(os.path.dirname(os.path.abspath(self.path))).free < FILM_FLOOR:
                    self.why = "the disk is nearly full"
                    return
                name = f"{self.path}_{time.strftime('%H%M%S')}"
                while os.path.exists(name + ".mp4"):
                    name += "b"
                parts.append(name)
                while self.keep and len(parts) > self.keep:
                    old = parts.pop(0)
                    for e in (".mp4", ".times"):
                        with contextlib.suppress(OSError):
                            os.remove(old + e)
                # in pieces: a film cut by a crash still plays
                out = av.open(name + ".mp4", "w", options={"movflags": "frag_keyframe+empty_moov+default_base_moof"})
                s = out.add_stream("libx264", rate=FILM_FPS, options={"preset": "veryfast", "crf": "27", "g": "30"})
                s.width, s.height, s.pix_fmt, s.thread_count = *self.size, "yuv420p", 1
                s.time_base = s.codec_context.time_base = _ms()
                times, t0, last = open(name + ".times", "w"), f.t, -1
            if f.fourcc == "MJPG":
                if dec is None:
                    dec = av.CodecContext.create("mjpeg", "r")
                imgs = dec.decode(av.Packet(f.raw))
                if not imgs:
                    continue
                img = imgs[0].reformat(format="yuv420p")
            elif f.fourcc == "YUYV":
                a = np.frombuffer(f.raw, np.uint8).reshape(self.size[1], self.size[0], 2)
                img = av.VideoFrame.from_ndarray(a, format="yuyv422").reformat(format="yuv420p")
            else:
                img = av.VideoFrame.from_ndarray(f.rgb(), format="rgb24").reformat(format="yuv420p")
            last = max(last + 1, round(1000 * (f.t - t0)))
            img.pts, img.time_base = last, _ms()
            for p in s.encode(img):
                out.mux(p)
            times.write(f"{wall:.3f}\n")

    def close(self):
        with contextlib.suppress(queue.Full):
            self.q.put(None, timeout=2)
        self.th.join(5)


def _ms():
    from fractions import Fraction

    return Fraction(1, 1000)


# ====================================================================== who looks after one camera
class _Ask:
    def __init__(self, k: int):
        self.k, self.after, self.wall = k, time.monotonic(), time.time()
        self.done, self.got = threading.Event(), None


class Keeper(threading.Thread):
    """Starts one camera's program, listens to it, and starts it again when it goes silent."""

    count = itertools.count(1)

    def __init__(self, seat, spec, opening: threading.Lock, say=print, on: bool = True, smaller=None):
        """``spec``: f() -> what to open now, or a text saying why it can't be. ``smaller``: f() asks for the usual pictures instead of bigger ones,
        for a camera that never gave one."""
        super().__init__(daemon=True, name=f"camera {seat}")
        self.seat, self.spec, self.opening, self.say, self.smaller = seat, spec, opening, say, smaller
        self.on, self.end, self.first = threading.Event(), threading.Event(), threading.Event()
        if on:
            self.on.set()
        self.lock, self.asks, self.todo = threading.Lock(), {}, []
        self.state, self.starts, self.restarts, self.frames, self.missing = "off", 0, 0, 0, 0
        self.film_lost, self.light, self.last, self.film, self.told = 0, {}, None, None, []
        self.pid = None

    def tell(self, m: tuple):
        with self.lock:
            if m[0] == "film":
                self.film = m if m[1] else None
            if m[0] in ("show", "photo"):                        # only the last one counts
                self.todo = [x for x in self.todo if x[0] not in ("show", "photo")]
                self.told = [m]
            self.todo.append(m)

    def ask(self) -> _Ask:
        a = _Ask(next(self.count))
        with self.lock:
            self.asks[a.k] = a
        return a

    def forget(self, a: _Ask):
        with self.lock:
            self.asks.pop(a.k, None)

    def run(self):
        pause = 0.0
        while not self.end.wait(pause):
            if not self.on.wait(0.1):
                pause = 0.0
                continue
            spec = self.spec()
            if isinstance(spec, str):
                self.state, pause = spec, 1.0
                continue
            t0, had = time.monotonic(), self.frames
            why = self._live(spec)
            if self.end.is_set() or not self.on.is_set():
                self.state = "off"
                continue
            self.restarts += 1
            if self.smaller and not self.first.is_set() and ("silent" in why or " gives " in why):
                self.say(f"camera {self.seat}: no bigger pictures from it ({why}). The usual ones then")
                self.smaller()
                self.smaller = None
            self.state = f"{why}: started again"
            self.say(f"camera {self.seat}: {why}. Starting it again")
            pause = 0.2 if self.frames > had + 30 else min(5.0, 1.0 + time.monotonic() - t0)

    def _live(self, spec: dict) -> str:
        """One life of the camera's program. Returns why it ended."""
        self.opening.acquire()                                   # one camera opens at a time, until its first frame
        held = True
        self.state = "starting"
        p, sent = None, set()
        first, base, lost = False, self.frames, self.missing
        try:
            p = _Program(spec)
            here = p.here
            self.starts, self.pid = self.starts + 1, p.pid
            with self.lock:
                self.todo = [*self.told, *([self.film] if self.film else []),
                             *(x for x in self.todo if x[0] not in ("show", "photo", "film"))]
            heard = time.monotonic()
            while not self.end.is_set() and self.on.is_set():
                with self.lock:
                    out, self.todo = self.todo, []
                    out += [("take", a.k, a.after) for a in self.asks.values() if a.k not in sent]
                for m in out:
                    here.send(m)
                    if m[0] == "take":
                        sent.add(m[1])
                if here.poll(0.02):
                    m = here.recv()
                    if m[0] == "beat":
                        heard = time.monotonic()
                        self.last, self.frames, self.missing, self.film_lost = m[1], base + m[2], lost + m[3], m[4]
                        if not first:
                            first, held = True, False
                            self.state = "on"
                            self.opening.release()
                            self.first.set()
                    elif m[0] == "shot":
                        with self.lock:
                            a = self.asks.pop(m[1], None)
                        if a:
                            a.got = m[2:]
                            a.done.set()
                    elif m[0] == "on":
                        self.light = m[1]
                    elif m[0] == "no":
                        return m[1]
                elif time.monotonic() - heard > (SILENT if first else START_WAIT):
                    return f"silent for {time.monotonic() - heard:.1f} s"
                elif not p.alive():
                    return "its program stopped"
            return ""
        except (EOFError, OSError) as e:
            return "its program stopped" if p else f"its program can't be started ({e})"
        finally:
            if p:
                p.end(1.0 if first else 0.3)
            if held:
                self.opening.release()                           # only now: this camera is closed

    def report(self) -> dict:
        return {"state": self.state, "frames": self.frames, "missing": self.missing, "restarts": self.restarts,
                "starts": self.starts, "film_lost": self.film_lost, "light": self.light,
                "last_s": None if self.last is None else round(time.monotonic() - self.last, 2)}


# ====================================================================== the five of them
class Cameras:
    def __init__(self, seats=SEATS, pretend: bool = False, one: bool = False, say=print, find=None, modes: dict | None = None):
        """``find``: f() -> [camfind.Found] (tests). ``modes``: {seat: ((wide, high), frames/s, format)}."""
        self.pretend, self.one, self.say, self._find = pretend, one, say, find
        from edwin_real import eye

        self.modes = {s: (WIDE_MODE if s == "table" else ARM_MODE) for s in seats}
        self.modes.update(modes or ({} if pretend else eye.modes(seats)))
        self.light_now = load_light()
        self._opening, self._only = threading.Lock(), threading.Lock()
        self.keepers = {s: Keeper(s, lambda s=s: self._spec(s), self._opening, say, on=not one,
                                  smaller=(lambda s=s: self.modes.update({s: ARM_MODE})) if s != "table" and self.modes[s] != ARM_MODE else None) for s in seats}
        self._started = False

    def _spec(self, seat):
        light = None if seat == "table" else self.light_now
        if self.pretend:
            return {"seat": seat, "pretend": True, "mode": self.modes[seat], "light": light}
        from edwin_real import camfind

        there = [f for f in (self._find or camfind.find)() if f.seat == seat]
        if not there:
            return "not plugged in"
        if len(there) > 1:
            return "two cameras have this seat"
        return {"seat": seat, "dev": there[0].dev, "mode": self.modes[seat], "light": light}

    # ---- on and off --------------------------------------------------------------------------------------------------
    def start(self, wait: float = START_WAIT) -> "Cameras":
        """They open one after the other. Returns once each has given a frame, or had ``wait`` s more to."""
        if not self._started:
            self._started = True
            atexit.register(self.close)
            for k in self.keepers.values():
                k.start()
        if not self.one:
            for k in self.keepers.values():
                end = time.monotonic() + wait
                while not k.first.wait(0.05) and time.monotonic() < end and k.state in ("off", "starting"):
                    pass
        return self

    def close(self):
        for k in self.keepers.values():
            k.end.set()
        for k in self.keepers.values():
            if k.is_alive():
                k.join(4)
        with contextlib.suppress(Exception):
            atexit.unregister(self.close)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    # ---- a picture ---------------------------------------------------------------------------------------------------
    def take(self, seat, wait: float = TAKE_WAIT) -> Shot:
        """A picture whose light was gathered after this call. Raises ``CameraError`` after ``wait`` s without one."""
        k = self._keeper(seat)
        with self._only if self.one else contextlib.nullcontext():
            if self.one:
                k.on.set()
            a = k.ask()
            try:
                if not a.done.wait(wait):
                    raise CameraError(f"camera {seat}: no picture in {wait:.0f} s ({k.state})")
            finally:
                k.forget(a)
                if self.one:
                    k.on.clear()
                    while k.state != "off" and k.is_alive():       # the next one opens only once this one is closed
                        time.sleep(0.01)
        from edwin_real.webcam import to_rgb

        t, n, fourcc, size, raw = a.got
        came = a.wall + (t - a.after) - late(self.modes[seat][1])
        return Shot(to_rgb(raw, fourcc, size), seat, a.wall, came,
                    {"camera": seat, "asked": round(a.wall, 3), "began": round(came, 3), "frame": n, "light": k.light,
                     "restarts": k.restarts})

    def _keeper(self, seat) -> Keeper:
        if seat not in self.keepers:
            raise CameraError(f"no camera {seat} here: there is {', '.join(map(str, self.keepers))}")
        return self.keepers[seat]

    def size(self, seat) -> tuple:
        return self.modes[seat][0]

    def tell(self, seat, m: tuple):
        self._keeper(seat).tell(m)

    def state(self) -> dict:
        return {str(s): k.report() for s, k in self.keepers.items()}

    # ---- the light ---------------------------------------------------------------------------------------------------
    def set_light(self, light: dict, keep: bool = True) -> dict:
        self.light_now = {k: int(light[k]) for k in LIGHT}
        for s, k in self.keepers.items():
            if s != "table":
                k.tell(("light", self.light_now))
        if keep:
            save_light(self.light_now)
        return self.light_now

    def find_light(self, say=print) -> dict:
        """One setting for the four arms' cameras: the exposure whose pictures are neither dark nor burnt, then the white
        balance in which what's white leans neither to red nor to blue. The arms' cameras must see the paper or the grid, lit as in the game."""
        from edwin_real import boardfind

        seats = [s for s, k in self.keepers.items() if s != "table" and (not isinstance(self._spec(s), str) if self.one else k.state == "on")]
        if not seats:
            raise CameraError("no arm's camera is on")

        def look(light):
            self.set_light(light, keep=False)
            if not self.one:                                     # else each one starts with it
                time.sleep(0.5)
            return [self.take(s).rgb[::4, ::4].astype(float) for s in seats]

        best = None
        for e, g in LADDER:
            a = np.concatenate([x[::2, ::2].reshape(-1, 3) for x in look({**LIGHT, "exposure": e, "gain": g})])
            mean, burnt = a.mean(), (a.min(1) > 250).mean()
            say(f"  exposure {e / 10:.1f} ms, gain {g}: brightness {mean:.0f} of 255, {100 * burnt:.0f} % burnt")
            off = abs(mean - BRIGHT) + 300 * burnt
            if best is None or off < best[0]:
                best = (off, e, g)
            elif mean > BRIGHT:
                break
        light, lean = {"exposure": best[1], "gain": best[2]}, None
        for k in WARMTH:
            x = float(np.mean([abs(math.log(w[2] / w[0])) for w in map(boardfind.white, look({**light, "white_balance": k}))]))
            say(f"  white balance {k} K: in what's white, red and blue are {100 * x:.0f} % apart")
            if lean is None or x < lean[0]:
                lean = (x, k)
        light["white_balance"] = lean[1]
        return self.set_light(light)

    # ---- the films ---------------------------------------------------------------------------------------------------
    def film(self, folder: str | None, seats=None, keep: int = 0):
        """Film from now on into ``folder``, one film per camera; None: stop."""
        if self.one and folder:
            raise CameraError("no film with one camera on at a time")
        for s, k in self.keepers.items():
            if seats is None or s in seats:
                k.tell(("film", os.path.join(folder, f"camera_{s}") if folder else None, keep))


# exposure (0.1 ms) and gain, darker to brighter. Times that are whole beats of 60 Hz lamps, or the pictures flicker.
LADDER = ((83, 16), (83, 64), (166, 32), (166, 64), (166, 96), (333, 64), (333, 96), (500, 96), (500, 128))
BRIGHT = 118
WARMTH = range(2800, 6501, 370)                      # white balance, K


def _light_file() -> str:
    return os.path.join(home_folder(), "light.json")


def load_light() -> dict:
    if os.path.exists(_light_file()):
        with open(_light_file()) as f:
            return {**LIGHT, **json.load(f)}
    return dict(LIGHT)


def save_light(light: dict):
    with open(_light_file(), "w") as f:
        json.dump(light, f)


# ====================================================================== for other programs and other PCs
def serve(cams: Cameras, port: int = PORT):
    """The server, not started: ``serve(cams).serve_forever()``. Answers this PC only."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Answer(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code: int, body: bytes, kind: str, **more):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for k, v in more.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                if self.path == "/state":
                    return self._send(200, json.dumps({"pretend": cams.pretend, "one": cams.one, "cameras": cams.state()}).encode(),
                                      "application/json")
                if self.path.startswith("/picture/"):
                    s = self.path.rsplit("/", 1)[1]
                    shot = cams.take(int(s) if s.isdigit() else s)
                    return self._send(200, png(shot.rgb), "image/png", X_Shot=json.dumps(shot.info))
                self._send(404, b"/state, /picture/1 to /picture/4, /picture/table", "text/plain")
            except CameraError as e:
                self._send(503, str(e).encode(), "text/plain")

        def do_POST(self):
            try:
                if self.path == "/light":
                    return self._send(200, json.dumps(cams.find_light(say=lambda *_: None)).encode(), "application/json")
                self._send(404, b"/light", "text/plain")
            except CameraError as e:
                self._send(503, str(e).encode(), "text/plain")

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    return Server(("127.0.0.1", port), Answer)


class Remote:
    """The cameras of a ``serve`` somewhere: the same ``take`` and ``state``."""

    def __init__(self, address: str = f"http://127.0.0.1:{PORT}"):
        self.address = address.rstrip("/")

    def _get(self, what: str, wait: float, post: bool = False):
        import urllib.error
        import urllib.request

        q = urllib.request.Request(self.address + what, data=b"" if post else None)
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=wait) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            raise CameraError(e.read().decode()) from None
        except OSError as e:
            raise CameraError(f"the cameras' program doesn't answer at {self.address} ({e})") from None

    def take(self, seat, wait: float = TAKE_WAIT) -> Shot:
        from PIL import Image

        asked = time.time()
        body, head = self._get(f"/picture/{seat}", wait + 5)
        with Image.open(io.BytesIO(body)) as im:
            rgb = np.asarray(im.convert("RGB"))
        info = json.loads(head["X-Shot"])
        # this PC's clock for when it was asked; the other one's says how long after that the frame began
        return Shot(rgb, seat, asked, asked + (info["began"] - info["asked"]), {**info, "at": self.address})

    def state(self) -> dict:
        return json.loads(self._get("/state", 3)[0])["cameras"]

    def alive(self) -> dict | None:
        with contextlib.suppress(CameraError, ValueError):
            return json.loads(self._get("/state", 1)[0])
        return None

    def find_light(self, say=print) -> dict:
        return json.loads(self._get("/light", 300, post=True)[0])          # minutes, one camera at a time

    def start(self, wait: float = 0):
        self.state()
        return self

    def close(self):
        pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        pass


def png(rgb: np.ndarray) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "PNG", compress_level=1)
    return b.getvalue()

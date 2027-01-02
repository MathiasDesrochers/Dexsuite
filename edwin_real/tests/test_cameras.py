"""The cameras: who is who, what ``doctor`` says of each, and the program that hands out "arm 3's picture now", all on
pretend ones."""

import itertools
import json
import os
import random
import sys
import threading
import time

import numpy as np
import pytest

from edwin_real import camfind, camlook, camtest, doctor, seats
from edwin_real import cameras as C
from edwin_real.__main__ import main
from edwin_real.pretendcam import read_code
from edwin_real.webcam import CameraError, to_rgb

linux = pytest.mark.skipif(sys.platform != "linux", reason="cameras by Linux's own video calls")
SMALL = {s: ((800, 450), 30, "RGB3") for s in C.SEATS}
QUIET = dict(say=lambda *_: None)
FIND = camfind.find


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path / "home"))
    os.makedirs(tmp_path / "home", exist_ok=True)
    monkeypatch.setattr(camfind, "_known", {})
    return tmp_path / "home"


# ---- who is who ------------------------------------------------------------------------------------------------------
class Usb:
    """Linux's own files about the cameras plugged in, made up."""

    def __init__(self, root):
        self.root, self.n, self.serials = root, itertools.count(), {}
        os.makedirs(root / "class")

    def add(self, socket, kind, speed, serial="", name="Intel", hub_fast=True):
        vendor, product = kind.split(":")
        d = self.root / "usb" / socket
        parts = ("00", "03") if kind in camfind.REALSENSE else ("00",)
        for part in parts:
            p = d / f"{socket}:1.{int(part)}"
            p.mkdir(parents=True)
            (p / "bInterfaceNumber").write_text(part)
            for i in (0, 1):                                 # a picture and its notes, as Linux shows them
                v = self.root / "class" / f"video{next(self.n)}"
                v.mkdir()
                (v / "index").write_text(str(i))
                (v / "name").write_text(name)
                os.symlink(p, v / "device")
        for k, x in (("idVendor", vendor), ("idProduct", product), ("speed", str(speed)), ("product", name), ("devnum", "7")):
            (d / k).write_text(x + "\n")
        if kind in camfind.REALSENSE:
            self.serials[socket] = serial
        elif serial:
            (d / "serial").write_text(serial)
        if "." in socket and hub_fast:
            hub, port = socket.rsplit(".", 1)
            (self.root / "usb" / f"{hub}:1.0" / f"{hub}-port{port}" / "peer").mkdir(parents=True, exist_ok=True)

    def find(self):
        return FIND(str(self.root / "class"), lambda: self.serials)

    def doctor(self, monkeypatch, trial=lambda f: "", running=None):
        monkeypatch.setattr(os, "access", lambda *_: True)
        return doctor.cameras(str(self.root / "class"), lambda: self.serials, running or {}, trial)


@pytest.fixture
def usb(tmp_path):
    return Usb(tmp_path / "sys")


D435I, D435, WIDE = "8086:0b3a", "8086:0b07", "0c45:6366"


@linux
def test_each_camera_by_its_serial_number_and_its_colour_picture(usb):
    usb.add("2-1", D435I, 5000, "S-ONE")
    usb.add("1-6.1.2", D435, 480, "S-TWO")
    usb.add("1-5", WIDE, 480, "HU1", name="Wide Camera")
    a, b, c = usb.find()
    assert [x.serial for x in (a, b, c)] == ["S-ONE", "S-TWO", "HU1"]
    assert [x.dev for x in (a, b, c)] == ["/dev/video2", "/dev/video6", "/dev/video8"], "not the part that gives colour"
    assert (a.slow, b.slow, c.slow) == (False, True, False), "a plain webcam is as fast as it gets"
    assert (a.name, c.name, b.hub) == ("RealSense D435i", "Wide Camera", "1-6")


@linux
def test_without_the_tool_a_camera_is_known_by_its_socket(usb):
    usb.add("2-1", D435I, 5000)
    usb.serials.clear()
    x, = usb.find()
    assert (x.serial, x.by_socket) == ("socket 2-1", True)
    seats.give("camera", x.serial, 3)
    assert usb.find()[0].seat == 3


def test_what_realsenses_tool_says():
    text = ("Device info: \n    Name                          : \tIntel RealSense D435\n    Serial Number                 : \t111\n"
            "    Asic Serial Number            : \t999\n    Physical Port                 : \t"
            "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-6/1-6.1/1-6.1.2/1-6.1.2:1.0/video4linux/video8\n")
    assert camfind.parse(text) == {"1-6.1.2": "111"}, "the USB one is another number than the sticker's"


@linux
@pytest.mark.parametrize("socket, fast, part", [("1-6.1.2", True, "cable"), ("1-6.1.2", False, "hub"), ("1-7", False, "pc")])
def test_which_part_of_a_slow_link_to_change(usb, monkeypatch, socket, fast, part):
    usb.add(socket, D435, 480, "S", hub_fast=fast)
    seats.give("camera", "S", 1)
    x, = usb.doctor(monkeypatch)
    assert usb.find()[0].slow_part == part
    assert (x.mark, x.what, x.do) == ("NO", "camera 1", camfind.WHAT_TO_DO[part]) and "slow USB link" in x.text


@linux
def test_what_doctor_says_of_each(usb, monkeypatch):
    x, = usb.doctor(monkeypatch)
    assert (x.mark, x.text) == ("--", "none plugged in")
    usb.add("2-1", D435I, 5000, "S-ONE")
    usb.add("2-2", D435I, 5000, "S-TWO")
    usb.add("1-5", WIDE, 480, "HU1")
    new = usb.doctor(monkeypatch)
    assert [x.mark for x in new] == ["NEW"] * 3 and "--which -ONE" in new[0].do and "seat table --camera" in new[2].do
    seats.give("camera", "S-ONE", 1)
    seats.give("camera", "HU1", "table")
    seats.give("camera", "GONE", 4)
    say = {x.what: x for x in usb.doctor(monkeypatch)}
    assert [say[k].mark for k in ("camera 1", "camera table", "camera", "camera 4")] == ["OK", "OK", "NEW", "--"]
    silent = {x.what: x for x in usb.doctor(monkeypatch, trial=lambda f: "no picture" if f.serial == "S-ONE" else "")}
    assert silent["camera 1"].mark == "NO" and "plug it back" in silent["camera 1"].do and silent["camera table"].mark == "OK"
    busy = usb.doctor(monkeypatch, trial=lambda f: doctor.BUSY)[0]
    assert busy.mark == "NO" and "close that program" in busy.do
    # the cameras' own program has them: it's asked, they aren't opened
    on = {"cameras": {"1": {"state": "on", "last_s": 0.1}, "table": {"state": "silent for 2 s: started again", "last_s": 9.0}}}
    asked = []
    say = {x.what: x for x in usb.doctor(monkeypatch, trial=lambda f: asked.append(f.serial) or "", running=on)}
    assert say["camera 1"].mark == "OK" and say["camera table"].mark == "NO" and asked == ["S-TWO"]


@linux
def test_two_cameras_for_one_seat(usb, monkeypatch):
    usb.add("2-1", WIDE, 480, "HU1")
    usb.add("2-2", WIDE, 480, "HU1")                             # some makers give all theirs the same number
    seats.give("camera", "HU1", "table")
    a, b = usb.doctor(monkeypatch)
    assert a.mark == b.mark == "NO" and "two cameras have this seat" in a.text
    with C.Cameras(["table"], find=usb.find, **QUIET) as c:
        assert "two cameras" in c.state()["table"]["state"]


@linux
def test_two_slow_ones_on_one_hub_are_named_together(usb, monkeypatch):
    for s, n in (("1-6.1.1", "S-ONE"), ("1-6.1.2", "S-TWO"), ("1-1.3.2", "S-THREE")):
        usb.add(s, D435, 480, n)
    a, b, c = usb.doctor(monkeypatch)
    assert "S-TWO too, on the same hub" in a.text and "S-ONE too" in b.text and "same hub" not in c.text


@linux
def test_a_fifth_realsense_is_not_ours(usb, monkeypatch):
    for k in (1, 2, 3, 4):
        seats.give("camera", f"S{k}", k)
    usb.add("2-1", D435I, 5000, "THEIRS")
    x = next(x for x in usb.doctor(monkeypatch) if "THEIRS" in x.text)
    assert x.mark == "--" and "not ours" in x.text


@linux
def test_the_command_that_gives_a_camera_its_seat(usb, monkeypatch, capsys):
    monkeypatch.setattr(camfind, "find", usb.find)
    usb.add("1-5", WIDE, 480, "HU1")
    usb.add("2-1", D435I, 5000, "S-ONE")
    assert main(["seat", "1", "--camera"]) == 0 and seats.seat_of("camera", "S-ONE") == 1
    assert main(["seat", "table", "--camera"]) == 0 and seats.seat_of("camera", "HU1") == "table"
    usb.add("2-2", D435I, 5000, "S-0170")
    usb.add("2-3", D435I, 5000, "S-8347")
    capsys.readouterr()
    assert main(["seat", "2", "--camera"]) == 1 and "look all" in capsys.readouterr().out
    assert main(["seat", "2", "--camera", "--which", "8347"]) == 0 and seats.seat_of("camera", "S-8347") == 2
    assert main(["seat", "3", "--camera", "--which", "2-2"]) == 0 and seats.seat_of("camera", "S-0170") == 3
    assert main(["seat", "4", "--camera", "--which", "nothing"]) == 1
    assert main(["seat", "table"]) == 1 and seats.seat_of("gen3_lite", "S-ONE") is None


# ---- the pictures ----------------------------------------------------------------------------------------------------
def test_yuyv_to_rgb():
    for (y, u, v), rgb in (((235, 128, 128), (255, 255, 255)), ((16, 128, 128), (0, 0, 0)), ((81, 90, 240), (255, 0, 0)),
                           ((145, 54, 34), (0, 255, 0)), ((41, 240, 110), (0, 0, 255))):
        a = to_rgb(bytes([y, u, y, v] * 8), "YUYV", (4, 4))
        assert a.shape == (4, 4, 3) and np.abs(a.astype(int) - rgb).max() <= 2, (rgb, a[0, 0])


@pytest.fixture(scope="module")
def cams(tmp_path_factory):
    old = os.environ.get("EDWIN_REAL_HOME")
    os.environ["EDWIN_REAL_HOME"] = str(tmp_path_factory.mktemp("cams"))
    with C.Cameras(pretend=True, modes=SMALL, **QUIET) as c:
        yield c
    os.environ.pop("EDWIN_REAL_HOME") if old is None else os.environ.update(EDWIN_REAL_HOME=old)


def of(shot, wall=None):
    """(seat, how long after it was asked the picture was drawn (s)) as the picture itself says."""
    seat, t, _ = read_code(shot.rgb)
    return seat, t - (time.monotonic() - time.time()) - shot.asked


def test_a_hundred_requests_over_the_five(cams):
    """Check 3: always the right seat, never a picture older than the request."""
    rng, ages, wrong = random.Random(0), [], []
    for k in range(100):
        s = rng.choice(C.SEATS)
        shot = cams.take(s)
        seat, age = of(shot)
        ages.append(age)
        if seat != s or shot.seat != s or age < 0 or shot.began < shot.asked:
            wrong.append((k, s, seat, age))
    print(f"100 requests: {min(ages):.3f} to {max(ages):.3f} s after the request")
    assert not wrong and max(ages) < 1.0


def test_five_ask_at_once(cams):
    got = {}
    th = [threading.Thread(target=lambda s=s, i=i: got.__setitem__((s, i), cams.take(s))) for s in C.SEATS for i in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert len(got) == 20 and all(of(x)[0] == s and of(x)[1] > 0 for (s, _), x in got.items())


@pytest.mark.parametrize("fault, seat", [("silent", 3), ("hang", 2)])
def test_a_silent_camera_is_started_again_alone(cams, fault, seat):
    before = cams.state()
    cams.tell(seat, ("break", fault))
    time.sleep(0.3)
    shot = cams.take(seat)                                       # asked while it's silent: it comes from the new start
    after = cams.state()
    assert of(shot)[0] == seat and of(shot)[1] > 0
    assert after[str(seat)]["restarts"] == before[str(seat)]["restarts"] + 1
    for s in map(str, C.SEATS):
        if s != str(seat):
            assert after[s]["restarts"] == before[s]["restarts"] and after[s]["missing"] - before[s]["missing"] <= 2
            assert after[s]["frames"] > before[s]["frames"] + 20, f"camera {s} noticed"


def test_a_program_that_is_killed_comes_back(cams):
    n = cams.state()["1"]["restarts"]
    os.kill(cams.keepers[1].pid, 9 if os.name == "posix" else 15)
    assert of(cams.take(1))[0] == 1 and cams.state()["1"]["restarts"] == n + 1


def test_the_light_is_the_same_on_the_four(cams):
    light = {"exposure": 333, "gain": 50, "white_balance": 5000}
    cams.set_light(light)
    time.sleep(0.5)
    st = cams.state()
    assert [st[str(s)]["light"] for s in (1, 2, 3, 4)] == [light] * 4 and st["table"]["light"] == {}
    cams.tell(4, ("break", "silent"))                            # and it's still so after a restart
    time.sleep(0.2)
    cams.take(4)
    assert cams.state()["4"]["light"] == light
    assert C.load_light() == light


def test_another_program_asks(cams):
    srv = C.serve(cams, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    far = C.Remote(f"http://127.0.0.1:{srv.server_address[1]}")
    try:
        assert far.alive()["pretend"] and set(far.state()) == {"1", "2", "3", "4", "table"}
        for s in C.SEATS:
            shot = far.take(s)
            assert of(shot)[0] == s and of(shot)[1] > 0 and shot.began >= shot.asked and shot.rgb.shape == (450, 800, 3)
        with pytest.raises(CameraError, match="no camera 7"):
            far.take(7)
    finally:
        srv.shutdown()
        srv.server_close()
    with pytest.raises(CameraError, match="doesn't answer"):
        far.take(1)
    assert far.alive() is None


def test_a_film_of_each(cams, tmp_path):
    av = pytest.importorskip("av")
    pytest.importorskip("fractions")
    if C.shutil.disk_usage(tmp_path).free < C.FILM_FLOOR:
        pytest.skip("too little room on this disk for films")
    r = camtest.run(cams, 0.06, str(tmp_path / "f"), say=lambda *_: None, every=1.5)
    assert not r["failed"] and r["pictures_asked"] >= 10 and all(x["frames"] > 60 for x in r["cameras"].values())
    time.sleep(1)
    films = sorted(p.name for p in (tmp_path / "f").glob("*.mp4"))
    assert len(films) == 5 and json.load(open(tmp_path / "f" / "test.json"))["cameras"].keys() == {"1", "2", "3", "4", "table"}
    for p in films:
        with av.open(str(tmp_path / "f" / p)) as v:
            n = sum(1 for _ in v.decode(video=0))
        times = [float(x) for x in open(tmp_path / "f" / p.replace(".mp4", ".times"))]
        assert n == len(times) > 25 and (np.diff(times) > 0).all() and abs(times[-1] - time.time()) < 60


def test_one_at_a_time():
    """The cables can't carry two at once: a camera is on only while its picture is taken."""
    with C.Cameras(pretend=True, one=True, modes=SMALL, **QUIET) as c:
        assert not any(k.pid for k in c.keepers.values())
        on, end = [], threading.Event()

        def count():
            while not end.wait(0.005):
                on.append(sum(k.state in ("on", "starting") and k.pid is not None for k in c.keepers.values()))

        th = threading.Thread(target=count)
        th.start()
        got, ths = {}, []
        for s in C.SEATS:
            ths.append(threading.Thread(target=lambda s=s: got.__setitem__(s, c.take(s))))
        [t.start() for t in ths]
        [t.join() for t in ths]
        end.set()
        th.join()
        assert {s: of(x)[0] for s, x in got.items()} == {s: s for s in C.SEATS} and max(on) == 1
        with pytest.raises(CameraError, match="no film"):
            c.film("x")


def test_the_light_one_at_a_time(monkeypatch):
    """Two cameras on one slow cable freeze each other: the light is found with one on at a time, and it's the same for the four."""
    monkeypatch.setattr(C, "LADDER", C.LADDER[2:4])
    monkeypatch.setattr(C, "WARMTH", C.WARMTH[4:6])
    with C.Cameras(pretend=True, one=True, modes=SMALL, **QUIET) as c:
        on, end = [], threading.Event()
        th = threading.Thread(target=lambda: [on.append(sum(k.state in ("on", "starting") and k.pid is not None for k in c.keepers.values()))
                                              for _ in iter(lambda: end.wait(0.005), True)])
        th.start()
        light = c.find_light(**QUIET)
        end.set()
        th.join()
        assert max(on) == 1 and (light["exposure"], light["gain"]) in C.LADDER and light["white_balance"] in C.WARMTH and C.load_light() == light
        assert all(c.take(s).info["light"] == light for s in (1, 2, 3, 4))


def test_the_white_balance_is_found_on_what_is_white(home, monkeypatch):
    """Not on the picture as a whole: a table of brown wood would make the grid blue. ``best``: in kelvin, where that camera gives white as white."""
    a = np.zeros((720, 1280, 3)) + (120, 80, 50)
    a[200:520, 500:760] = 200
    with C.Cameras(pretend=True, seats=(2, 3), one=True, modes=SMALL, **QUIET) as c:
        best = {2: 3900, 3: 4300}

        def take(seat):
            k = c.light_now["white_balance"] / best[seat]
            return C.Shot(np.clip(a * (k, 0.8, 1 / k), 0, 255).astype(np.uint8), seat, 0.0, 0.0)

        c.take = take
        assert c.find_light(**QUIET)["white_balance"] in (3910, 4280)


def test_the_light_when_two_share_a_slow_cable(home, monkeypatch, capsys):
    F, asked = camfind.Found, []
    there = [F("/dev/video2", "RealSense D435i", "1-6.1.1", "S1", 480, True), F("/dev/video4", "RealSense D435", "2-1", "S2", 5000, True),
             F("/dev/video6", "RealSense D435", "1-6.1.2", "S3", 480, True), F("/dev/video8", "RealSense D435i", "1-1.3", "S4", 480, True)]
    for k in (1, 2, 3, 4):
        seats.give("camera", f"S{k}", k)
    assert camfind.crowded((1, 2, 3, 4), there) == [[1, 3]] and not camfind.crowded((1, 2, 4), there) and not camfind.crowded((1, 2, 3, 4), there[1:])

    class Some:
        def __init__(self, those, one=False, **_):
            asked.append((list(those), one))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def find_light(self):
            return {}

    monkeypatch.setattr(C, "Cameras", Some)
    monkeypatch.setattr(C.Remote, "alive", lambda self: None)
    monkeypatch.setattr(camfind, "find", lambda: there)
    assert main(["light"]) == 0 and "cameras 1 and 3 share one slow link" in capsys.readouterr().out
    monkeypatch.setattr(camfind, "find", lambda: there[1:])
    assert main(["light"]) == 0 and "share" not in capsys.readouterr().out
    assert asked == [([1, 2, 3, 4], True), ([1, 2, 3, 4], False)]


def test_a_camera_that_is_not_there_says_so():
    with C.Cameras([1], find=list, **QUIET) as c:
        with pytest.raises(CameraError, match="not plugged in"):
            c.take(1, wait=0.5)


def test_look(capsys, home):
    assert main(["look", "3", "--pretend"]) == 0
    path = capsys.readouterr().out.split()[-1]
    from PIL import Image

    assert os.path.dirname(path) == str(home / "pictures") and Image.open(path).size == (1280, 720)
    F = camfind.Found
    there = [F("/dev/video2", "RealSense D435i", "1-6.1", "S-ONE", 480, True), F("/dev/video6", "Wide", "1-5", "HU1", 480, False)]
    out = camlook.everyone(there, say=print, shoot=lambda f, n: np.zeros((720, 1280, 3), np.uint8) if f.realsense else None)
    t = capsys.readouterr().out
    assert "S-ONE" in t and "gave no picture" in t and Image.open(out).size[0] == 1606


def test_the_cameras_that_have_a_seat(capsys, home, monkeypatch):
    """Three arms and the wide camera: nobody waits for a fourth arm's, and one that has a seat but isn't there is still missed."""
    from edwin_real import seats

    asked = []

    class Some:
        def __init__(self, seats=C.SEATS, **kw):
            asked.append(tuple(seats))
            raise CameraError("enough")

    monkeypatch.setattr(C, "Cameras", Some)
    monkeypatch.setattr(C.Remote, "alive", lambda self: False)
    assert main(["cameras", "--pretend", "--test", "60"]) == 1
    for s in (2, 3, 4, "table"):
        seats.give("camera", f"S{s}", s)
    assert main(["cameras", "--test", "60"]) == 1 and main(["light"]) == 1
    assert asked == [C.SEATS, (2, 3, 4, "table"), (2, 3, 4)]

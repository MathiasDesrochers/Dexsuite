"""The doctor: with nothing plugged in, on pretend robots that are well, and on pretend robots with each thing wrong."""

import os
import socket
import sys

import pytest

from edwin_real import boards, doctor, seats
from edwin_real.__main__ import main
from edwin_real.standin import StandIn

linux = pytest.mark.skipif(sys.platform != "linux", reason="serial lines and network plugs: Linux only")
LOGIN = ("a", "b")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    monkeypatch.delenv("EDWIN_ARM_LOGIN", raising=False)
    return tmp_path


def one(**kw):
    """The doctor's line for one pretend arm."""
    seats.give("gen3_lite", "STAND-IN", 2)
    fault = kw.pop("fault", False)
    with StandIn(**kw) as s:
        if fault:
            s.fault()
        x, _ = doctor.gen3(doctor.Link(s.ip, s.port, login=LOGIN))
        assert set(s.calls) <= {"CreateSession", "CloseSession", "GetProductConfiguration", "GetFirmwareBundleVersions",
                                "ReadAllActions", "ReadAllProtectionZones", "GetSerialNumber", "GetFirmwareVersion"}, "the doctor did more than read"
    return x


# ---- the Gen3 lite ---------------------------------------------------------------------------------------------------
def test_nothing_plugged_in(monkeypatch):
    monkeypatch.setattr(doctor.usb, "plugs", list)
    assert [x.mark for x in doctor.gen3_all()] == ["--"]
    seats.give("gen3_lite", "A1", 1)
    x, = doctor.gen3_all()
    assert (x.mark, x.what, x.text) == ("--", "Gen3 lite 1", "not plugged in, or not on")


def test_an_arm_that_is_well():
    x = one()
    assert x.mark == "OK" and x.what == "Gen3 lite 2" and "firmware 2.3.4" in x.text and "joints -3  21  145" in x.text


@pytest.mark.parametrize("kw, says", [
    (dict(fault=True), "IN FAULT"), (dict(firmware="2.5.1"), "firmware 2.5.1"), (dict(model_id=1), "isn't a Gen3 lite")])
def test_an_arm_that_is_not(kw, says):
    x = one(**kw)
    assert x.mark == "NO" and says in x.text and x.do


def test_no_login_no_answer():
    with StandIn() as s:
        x, _ = doctor.gen3(doctor.Link(s.ip, s.port))
        assert x.mark == "NO" and "login" in x.text and "login.txt" in x.do and s.calls == []
        x, _ = doctor.gen3(doctor.Link(s.ip, s.port, login=("", "")))
        assert x.mark == "NO" and "login right?" in x.do
    with socket.socket() as nobody:                      # a port nobody listens to
        nobody.bind(("127.0.0.1", 0))
        x, _ = doctor.gen3(doctor.Link("127.0.0.1", nobody.getsockname()[1], login=LOGIN))
    assert x.mark == "NO" and "doesn't answer" in x.text and "green" in x.do


def test_plugs_without_their_settings(monkeypatch):
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [doctor.usb.Plug("usb0", "rndis_host", True, "1:2"),
                                                      doctor.usb.Plug("arm9", "rndis_host", False)])
    b, a = doctor.gen3_all()
    assert a.mark == b.mark == "NO" and "root_setup.sh" in a.do and "no address yet" in b.text


def test_an_arm_on_another_driver(monkeypatch):
    P = doctor.usb.Plug
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [P("usb0", "cdc_ether", False, "0525:a4a2")])
    x, = doctor.gen3_all()                                # the root script knows it: it only needs plugging again
    assert x.mark == "NO" and "hasn't got its settings" in x.text and "plug it back" in x.do
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [P("enx1", "cdc_ncm", False, "1234:5678")])
    x, = doctor.gen3_all()                                # nobody knows it
    assert x.mark == "NO" and "cdc_ncm" in x.text and "1234:5678" in x.text and "agent" in x.do
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [P("enx2", "r8152", False, "0bda:8153")])
    a, b = sorted(doctor.gen3_all(), key=lambda x: x.what)       # an adapter: no fault, and no arm
    assert a.mark == b.mark == "--" and "none plugged in" in a.text and "r8152" in b.text


@linux
def test_plugs_reads_the_plug_not_its_hub(tmp_path, monkeypatch):
    def plug(name, driver, maker, wifi=False):
        hub = tmp_path / "devices" / f"hub-{name}"
        dev = hub / "arm" / "if0"
        dev.mkdir(parents=True)
        for d, v in ((hub, "05e3"), (hub / "arm", maker)):
            (d / "idVendor").write_text(v + "\n")
            (d / "idProduct").write_text("0001\n")
        (tmp_path / "drivers" / driver).mkdir(parents=True, exist_ok=True)
        (dev / "driver").symlink_to(tmp_path / "drivers" / driver)
        (tmp_path / "net" / name).mkdir(parents=True)
        (tmp_path / "net" / name / "device").symlink_to(dev)
        if wifi:
            (tmp_path / "net" / name / "phy80211").mkdir()

    plug("usb0", "rndis_host", "1234")
    plug("usb1", "cdc_ether", "0525")
    plug("enx1", "cdc_ncm", "1234")
    plug("enx2", "r8152", "0bda")
    plug("wlx1", "rtl8xxxu", "0bda", wifi=True)
    names = ["lo", "eno1", "usb0", "usb1", "enx1", "enx2", "wlx1"]
    monkeypatch.setattr(doctor.usb, "_NET", str(tmp_path / "net"))
    monkeypatch.setattr(doctor.usb.socket, "if_nameindex", lambda: list(enumerate(names, 1)))
    ps = {p.name: p for p in doctor.usb.plugs()}
    assert list(ps) == ["usb0", "usb1", "enx1", "enx2"]
    assert ps["usb1"].usb == "0525:0001"
    assert [n for n, p in ps.items() if p.like_an_arm] == ["usb0", "usb1"] and [n for n, p in ps.items() if p.maybe] == ["enx1"]


# ---- seats -----------------------------------------------------------------------------------------------------------
def test_seats():
    assert "seat 1" in doctor.take_seat("gen3_lite", ["A"], 1)
    doctor.take_seat("gen3_lite", ["A", "B"], 2)
    assert seats.seat_of("gen3_lite", "B") == 2 and seats.free("gen3_lite") == [3, 4]
    for there, n in ((["C"], 1), (["C", "D"], 3), ([], 3), (["A", "B"], 3)):
        with pytest.raises(seats.SeatError):
            doctor.take_seat("gen3_lite", there, n)
    doctor.take_seat("gen3_lite", ["C"], 1, replace=True)
    assert seats.seat_of("gen3_lite", "A") is None and seats.serial_at("gen3_lite", 1) == "C"
    doctor.take_seat("gen3_lite", ["C"], 4)
    assert seats.serial_at("gen3_lite", 1) is None and seats.serial_at("so101", 4) is None


def test_a_seat_nobody_has(capsys, home):
    (home / "login.txt").write_text("a\nb\n")
    assert main(["--seat", "3", "read"]) == 1 and "no arm has seat 3 yet" in capsys.readouterr().out


# ---- the SO-101 ------------------------------------------------------------------------------------------------------
@linux
@pytest.mark.parametrize("kw, mark, says", [
    ({}, "OK", "6 motors of 6, 7.4 V"), (dict(volts=12.1), "OK", "(12 V arm)"), (dict(volts=5.0), "OK", "(7.4 V arm)"),
    (dict(motors=()), "NO", "no motor answers"), (dict(motors=(1, 2, 3)), "NO", "motor 4, 5, 6"),
    (dict(volts=3.9), "NO", "power supply"), (dict(celsius=71), "NO", "too hot")])
def test_an_so101(kw, mark, says):
    seats.give("so101", "B7", 3)
    p = boards.PretendBoard("B7", **kw)
    with p as b:
        x = doctor.so101(b)
    assert x.mark == mark and x.what == "SO-101 3" and says in str(x) and p.other == 0


@linux
def test_an_so101_that_cannot_be_opened(tmp_path):
    x = doctor.so101(boards.Board(str(tmp_path / "gone"), "1a86:55d3", "B7"))
    assert x.mark == "NO" and x.do


def test_a_garbled_answer_is_no_answer():
    good = b"\xff\xff\x01\x0a\x00" + bytes([0, 8, 0, 0, 0, 0, 74, 30])
    good += bytes([~sum(good[2:]) & 0xFF])
    assert boards.answer(b"\x00\xff" + good, 1, 8)[1][6] == 74
    assert boards.answer(good[:-1] + b"\x00", 1, 8) is None and boards.answer(good, 2, 8) is None


def usb_device(root, name, where, **files):
    d = root / "usb" / where
    (d / "if0").mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (d / k).write_text(v + "\n")
    c = root / "class" / name
    c.mkdir(parents=True)
    os.symlink(d / "if0", c / "device")
    return c


@linux
def test_boards_and_cameras_are_recognised(tmp_path, monkeypatch):
    usb_device(tmp_path, "ttyACM0", "1-4.1", idVendor="1a86", idProduct="55d3", serial="5A68")
    usb_device(tmp_path, "ttyUSB0", "1-4.2", idVendor="1a86", idProduct="7523")
    usb_device(tmp_path, "ttyUSB1", "1-4.3", idVendor="0403", idProduct="6014", serial="LEAP")
    a, b = boards.find(str(tmp_path / "class"))
    assert (a.dev, a.serial, a.by_socket) == ("/dev/ttyACM0", "5A68", False)
    assert (b.dev, b.serial, b.by_socket) == ("/dev/ttyUSB0", "socket 1-4.2", True)

    for i, (where, speed) in enumerate((("2-1", "5000"), ("1-7", "480"))):
        c = usb_device(tmp_path / "v", f"video{i}", where, idVendor="8086", idProduct="0b3a", serial=f"C{i}", speed=speed)
        (c / "name").write_text("Intel\n")
    monkeypatch.setattr(os, "access", lambda *_: True)
    seats.give("camera", "C0", 2)
    good, slow = doctor.cameras(str(tmp_path / "v" / "class"), serials=dict, running={}, trial=lambda f: "")
    assert good.mark == "OK" and "D435i C0" in good.text and slow.mark == "NO" and "USB 3" in slow.do


# ---- the whole of it -------------------------------------------------------------------------------------------------
@linux
def test_the_command_on_pretend_robots(capsys, monkeypatch):
    monkeypatch.setattr(doctor, "pc", list)
    monkeypatch.setattr(doctor, "cameras", list)
    assert main(["doctor", "--pretend"]) == 0
    t = capsys.readouterr().out
    assert t.count("NEW Gen3 lite") == 4 and t.count("NEW SO-101") == 4 and "8 robots answering, 8 without a seat yet. Nothing to fix" in t
    for k in range(4):
        seats.give("gen3_lite", f"PRETEND-{k + 1}", k + 1)
        seats.give("so101", f"PRETEND-B{k + 1}", 4 - k)
    assert main(["doctor", "--pretend"]) == 0
    t = capsys.readouterr().out
    assert t.count("OK  Gen3 lite") == 4 and t.count("OK  SO-101") == 4 and "without a seat" not in t


@linux
def test_an_arm_that_takes_the_internet(monkeypatch):
    class R:
        def __init__(self, t):
            self.stdout = t

    ways = {"get": "8.8.8.8 via 10.0.0.1 dev wlan src 10.0.0.2", "show": "default via 10.0.0.1 dev wlan\ndefault via 192.168.1.10 dev usb0 "}
    monkeypatch.setattr(doctor.subprocess, "run", lambda c, **_: R(ways[c[2]]))
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [doctor.usb.Plug("usb0", "rndis_host")])
    x = doctor._internet()
    assert x.mark == "NO" and "usb0" in x.text
    # on a driver nobody expected: its address gives it away
    monkeypatch.setattr(doctor.usb, "plugs", lambda: [doctor.usb.Plug("usb0", "cdc_ncm", False, "1234:5678")])
    assert doctor._internet().mark == "NO"
    ways["show"] = "default via 10.0.0.1 dev wlan\ndefault via 192.168.1.1 dev usb0 "       # somebody's adapter
    monkeypatch.setattr(doctor.socket, "create_connection", lambda *_, **__: socket.socket())
    assert doctor._internet().mark == "OK"


def test_an_arm_is_found_without_touching_the_others(tmp_path, monkeypatch):
    """By its number, once it has been seen: another arm may be in the middle of its update."""
    from edwin_real import doctor, usb
    from edwin_real.driver import LinkLost

    there = {"arm10": ("1-1.3", "A"), "arm11": ("1-1.1", "B"), "arm12": ("1-1.2", "C")}          # plug: its USB socket, its arm
    opened = []

    class Fake:
        def __init__(self, ip, login, g, plug, say):
            self.plug = plug

        def __enter__(self):
            opened.append(self.plug)
            self.serial = there[self.plug][1]
            if self.serial == "silent":
                raise LinkLost("no arm answers")
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path))
    monkeypatch.setattr(doctor, "Arm", Fake)
    monkeypatch.setattr(usb, "plugs", lambda: [usb.Plug(n) for n in there])
    monkeypatch.setattr(usb, "where", lambda n: there[n][0])

    def find(serial):
        opened.clear()
        return doctor.gen3_plug(("u", "p"), serial), list(opened)

    assert find("C") == ("arm12", ["arm10", "arm11", "arm12"])                  # never seen: one after the other
    assert find("C") == ("arm12", ["arm12"]) and find("A") == ("arm10", ["arm10"])
    there["arm15"] = there.pop("arm12")                                        # it restarted: another name, the same socket
    assert find("C") == ("arm15", ["arm15"])
    there["arm15"], there["arm11"] = ("1-1.2", "B"), ("1-1.1", "C")            # the cables were swapped
    plug, seen = find("C")
    assert plug == "arm11" and seen[0] == "arm15"
    assert find("C") == ("arm11", ["arm11"]) and find("B") == ("arm15", ["arm15"])
    there["arm11"] = ("1-1.1", "silent")
    assert find("C")[0] is None and find("nobody")[0] is None

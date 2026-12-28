"""Four pretend Gen3 lite on four cables, all at 192.168.1.10, as four real ones by USB. Run by ``test_four_arms.py``
inside a private network (``unshare -Urnm``), where making cables needs no root. Each arm is a program of its own at the
other end of its cable. A firewall like franka2's stands on our side: only answers come in.

``python four_arms.py arm <serial>`` is one such arm; ``python four_arms.py`` does the checks and prints them as JSON.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time

SERIALS = ["AR-ONE", "AR-TWO", "AR-THREE", "AR-FOUR"]
MOVES = {"ExecuteWaypointTrajectory", "SendGripperCommand", "SetServoingMode", "Stop", "ApplyEmergencyStop", "ClearFaults"}
IP = "192.168.1.10"


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def one_arm(serial):
    from edwin_real.standin import StandIn

    print("here", flush=True)
    sys.stdin.readline()                                     # the cable is in
    sh(f"ip link set lo up; ip addr add {IP}/24 dev eth0; ip link set eth0 up")
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    u.bind((IP, 10001))

    def echo():
        while True:
            _, who = u.recvfrom(100)
            u.sendto(serial.encode(), who)

    threading.Thread(target=echo, daemon=True).start()
    with StandIn(serial=serial, ip=IP, port=10000, rate=2) as s:
        print("on", flush=True)
        for line in sys.stdin:
            if line.strip() == "cable":                      # it was pulled, and is back
                sh(f"ip addr add {IP}/24 dev eth0; ip link set eth0 up")
            print(json.dumps({"q": s.q.tolist(), "calls": s.calls, "alone": s.stopped_alone, "moving": s.path is not None}),
                  flush=True)


class Far:
    """One arm's program, and its cable."""

    def __init__(self, serial, plug):
        self.p = subprocess.Popen(["unshare", "-n", sys.executable, os.path.abspath(__file__), "arm", serial],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.p.stdout.readline() == "here\n"
        self.cable(plug)
        self.p.stdin.write("\n")
        self.p.stdin.flush()
        assert self.p.stdout.readline() == "on\n"

    def cable(self, plug):
        self.plug = plug
        sh(f"ip link add {plug} type veth peer name eth0 netns {self.p.pid}; ip addr add 192.168.1.11/24 dev {plug}; "
           f"ip link set {plug} up")

    def ask(self, what="state"):
        self.p.stdin.write(what + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())


def main():
    import contextlib

    from edwin_real import doctor, guards, seats, usb
    from edwin_real.driver import Arm, ArmError

    out = {}
    sh("ip link set lo up; sysctl -qw net.ipv4.conf.all.rp_filter=2 net.ipv4.conf.default.rp_filter=2")
    wall = subprocess.run("iptables -A INPUT -i lo -j ACCEPT && iptables -A INPUT -m conntrack --ctstate INVALID -j DROP && "
                          "iptables -A INPUT -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT && iptables -P INPUT DROP",
                          shell=True, capture_output=True, text=True)
    out["firewall"] = wall.returncode == 0 or wall.stderr[-200:]
    far = [Far(s, f"arm{11 + i}") for i, s in enumerate(SERIALS)]
    login = ("a", "b")

    def link(i, **kw):
        return Arm(IP, login, guards.make(), go=True, plug=far[i].plug, expect=SERIALS[i], say=lambda *_: None, **kw)

    def sent(i):
        return [c for c in far[i].ask()["calls"] if c in MOVES]

    # who is who, whatever the order; the wrong one is refused
    out["found"] = doctor.gen3_serials(login) == {s: f.plug for s, f in zip(SERIALS, far)}
    try:
        with Arm(IP, login, guards.Guards(), plug=far[0].plug, expect=SERIALS[1]):
            out["wrong_arm"] = "taken!"
    except ArmError as e:
        out["wrong_arm"] = str(e)

    with contextlib.ExitStack() as st:
        arms = [st.enter_context(link(i)) for i in range(4)]
        # read all four at the same time
        reads, slow = [0] * 4, [0.0] * 4

        def many(i, n=100):
            for _ in range(n):
                t = time.time()
                arms[i].read(tries=1)
                slow[i] = max(slow[i], time.time() - t)
                reads[i] += 1

        ths = [threading.Thread(target=many, args=(i,)) for i in range(4)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        out["reads"], out["slowest_ms"] = reads, round(1000 * max(slow), 1)
        out["reading_sent_nothing"] = [sent(i) for i in range(4)] == [[]] * 4

        # move the second: only it moves
        q0 = [f.ask()["q"] for f in far]
        arms[1].joint(6, 20)
        q1 = [f.ask()["q"] for f in far]
        out["moved"] = [round(max(abs(a - b) for a, b in zip(x, y)), 2) for x, y in zip(q0, q1)]
        out["others_heard_nothing"] = [sent(i) for i in (0, 2, 3)] == [[]] * 3

        # the third and the fourth move at once; the third is stopped on the way, the fourth gets there
        done = {}

        def go(i, **kw):
            try:
                done[i] = arms[i].joint(6, 30, **kw)
            except ArmError as e:
                done[i] = str(e)

        ths = [threading.Thread(target=go, args=(2,), kwargs={"stop_after": 0.5, "quick": True}), threading.Thread(target=go, args=(3,))]
        [t.start() for t in ths]
        [t.join() for t in ths]
        q2 = [f.ask()["q"] for f in far]
        out["stopped"] = {"third_went": round(abs(q2[2][5] - q1[2][5]), 1), "fourth_went": round(abs(q2[3][5] - q1[3][5]), 1),
                          "fourth_was_told_to_stop": "ApplyEmergencyStop" in sent(3) or "Stop" in sent(3)}

        # the first and the fourth move; the fourth's cable is pulled
        done.clear()
        ths = [threading.Thread(target=go, args=(0,)), threading.Thread(target=go, args=(3,), kwargs={"speed": 0.5})]
        [t.start() for t in ths]
        while not far[3].ask()["moving"]:
            time.sleep(0.01)
        time.sleep(0.3)
        sh(f"ip link del {far[3].plug}")
        t = time.time()
        while far[3].ask()["moving"] and time.time() - t < 5:
            time.sleep(0.02)
        out["pulled"] = {"it_stopped_alone_after_s": round(time.time() - t, 2), "times": far[3].ask()["alone"]}
        [t.join(20) for t in ths]
        out["pulled"].update(we_say=str(done[3]), the_first=str(done[0]), others_answer=[len(arms[i].read().q) for i in (0, 1, 2)])

    # plugged back: another plug, the same arm
    far[3].cable("arm27")
    far[3].ask("cable")
    time.sleep(0.5)
    out["back_on"] = doctor.gen3_serials(login).get(SERIALS[3])

    # UDP, which Kinova's fast loop uses
    got = []
    for f in far:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
            u.settimeout(2)
            usb.bind(u, f.plug)
            u.sendto(b"who?", (IP, 10001))
            got.append(u.recv(100).decode())
    out["udp"] = got == SERIALS

    for i, s in enumerate(SERIALS):
        seats.give("gen3_lite", s, 4 - i)                    # not the order of plugging
    far[2].ask()
    lines = doctor.gen3_all(login=login)
    out["doctor"] = [f"{x.mark} {x.what} {x.text.split(',')[0]}" for x in lines]
    for f in far:
        f.p.kill()
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    one_arm(sys.argv[2]) if len(sys.argv) > 2 else main()

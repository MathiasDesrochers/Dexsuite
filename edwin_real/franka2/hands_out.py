"""A tiny DHCP server, for ``try_root.sh``: what a Kinova arm does by itself on its USB cable. It hands out 192.168.1.50
and says "I'm the way to the internet". ``python3 hands_out.py <interface>``. Only ever run in the private network there."""

import socket
import sys

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, sys.argv[1].encode())
s.bind(("", 67))
ME, YOU = socket.inet_aton("192.168.1.10"), socket.inet_aton("192.168.1.50")
while True:
    m = s.recv(2000)
    o, kind = m[240:], None
    while o and o[0] != 255:
        if o[0] == 0:
            o = o[1:]
            continue
        if o[0] == 53:
            kind = o[2]
        o = o[2 + o[1]:]
    say = {1: 2, 3: 5}.get(kind)                    # discover: offer; request: yes
    if say is None:
        continue
    print("asked for an address:", kind, flush=True)
    a = bytes([2, 1, 6, 0]) + m[4:8] + bytes(4) + bytes(4) + YOU + ME + bytes(4) + m[28:44] + bytes(192) + m[236:240]
    a += bytes([53, 1, say, 54, 4]) + ME + bytes([51, 4, 0, 0, 14, 16, 1, 4, 255, 255, 255, 0, 3, 4]) + ME + bytes([6, 4]) + ME
    s.sendto(a + b"\xff", ("255.255.255.255", 68))

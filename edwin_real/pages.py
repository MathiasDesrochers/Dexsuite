"""A web page per arm. By USB every Gen3 lite has the same address, so with several plugged in a browser can't say which
one it wants. Here each has its own: http://localhost:8001 for arm 1, to 8004 for arm 4, passed on to that arm's own page
through that arm's own cable. This PC only.

It carries what the browser and the arm say and changes none of it. What it adds is the page around it: the arm's number
in big, and two things the arm's page takes from its address, without which it would look for the arm at port 80: the port,
and the login.

An arm keeps its USB socket when it restarts, not the name Linux gives its plug. So the cables stay where they are while
this runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import socket
from dataclasses import dataclass

from edwin_real import usb

FIRST = 8000                     # arm 3: http://localhost:8003
ARM_PAGE = 80                    # where an arm has its page
COLOURS = {1: "1f6feb", 2: "1a7f37", 3: "9a6700", 4: "8250df"}
FRAME = """<!doctype html><html><head><meta charset="utf-8"><title>ARM {seat}</title><style>
body{{margin:0;height:100vh;display:flex;flex-direction:column;font:700 22px sans-serif}}
p{{margin:0;padding:6px 16px;background:#{colour};color:#fff}} small{{font-weight:400;font-size:14px}}
iframe{{flex:1;border:0}}
</style></head><body><p>ARM {seat} <small>{serial}</small></p><iframe src="/?{query}"></iframe></body></html>"""


@dataclass
class Page:
    """One arm's page. ``where``: the arm's USB socket."""

    seat: int
    serial: str
    where: str
    login: tuple[str, str] | None = None
    port: int = 0

    def __post_init__(self):
        self.port = self.port or FIRST + self.seat

    def frame(self) -> bytes:
        q = f"robotPort={self.port}"
        if self.login and all(re.fullmatch(r"[\w.-]+", x, re.ASCII) for x in self.login):       # the page doesn't decode
            q += "&username={}&password={}".format(*self.login)
        return _reply("200 OK", FRAME.format(seat=self.seat, serial=self.serial, colour=COLOURS[self.seat], query=q))

    async def to_arm(self):
        """A connection to this arm's own page, by its own cable."""
        plug = usb.plug_at(self.where)
        if plug is None:
            raise OSError("its USB plug isn't there")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setblocking(False)
            usb.bind(s, plug)
            await asyncio.wait_for(asyncio.get_running_loop().sock_connect(s, (usb.ARM_IP, ARM_PAGE)), 5)
            return await asyncio.open_connection(sock=s)
        except BaseException:
            s.close()
            raise

    async def answer(self, r, w):
        """One connection of the browser's."""
        aw = None
        try:
            first = await r.readuntil(b"\r\n\r\n")
            if first.startswith(b"GET / ") and b"\nupgrade:" not in first.lower():       # the bare address: the page around
                w.write(self.frame())                                                 # it. (The arm's websocket is there too)
                await w.drain()
                return
            try:
                ar, aw = await self.to_arm()
            except (OSError, asyncio.TimeoutError) as e:
                w.write(_reply("503 Service Unavailable", f"arm {self.seat} doesn't answer ({e or 'nothing in 5 s'}). If it's "
                               "restarting: wait, then load this page again. Else look at its cable and its light"))
                await w.drain()
                return
            aw.write(first)
            both = {asyncio.ensure_future(_carry(r, aw)), asyncio.ensure_future(_carry(ar, w))}
            await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
            _, left = await asyncio.wait(both, timeout=10)                     # one side is done: the other gets this long
            for t in left:
                t.cancel()
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass                                                               # the browser left
        finally:
            for x in (w, aw):
                if x is not None:
                    x.close()


async def _carry(r, w):
    with contextlib.suppress(OSError, RuntimeError):
        while data := await r.read(1 << 16):
            w.write(data)
            await w.drain()
        w.write_eof()


def _reply(status: str, text: str) -> bytes:
    b = text.encode()
    return (f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(b)}\r\n"
            "Cache-Control: no-store\r\nConnection: close\r\n\r\n").encode() + b


async def serve(pages: list[Page]):
    """Open them all. Returns the servers."""
    return [await asyncio.start_server(p.answer, "127.0.0.1", p.port) for p in pages]


def find(login, say=print) -> list[Page]:
    """The arms plugged in that have a seat."""
    from edwin_real import doctor, seats

    out = []
    for serial, plug in doctor.gen3_serials(login).items():
        seat = seats.seat_of("gen3_lite", serial)
        if seat is None:
            say(f"{serial} (on {plug}) has no seat yet, so no page: './edwin doctor' says how to give it one")
        else:
            out.append(Page(seat, serial, usb.where(plug), login))
    return sorted(out, key=lambda p: p.seat)


def run(login, say=print) -> int:
    pages = find(login, say)
    if not pages:
        say("no arm with a seat answers: './edwin doctor'")
        return 1

    async def forever():
        try:
            await serve(pages)
        except OSError as e:
            raise SystemExit(f"{e.strerror or e}: is this already running in another terminal?") from None
        for p in pages:
            say(f"arm {p.seat}: http://localhost:{p.port}    ({p.serial}, USB socket {p.where})")
        say("Leave the USB cables where they are while this runs. Ctrl+C ends it.")
        await asyncio.Event().wait()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(forever())
    return 0

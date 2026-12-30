"""A page per arm: two pretend arms at one address, told apart by their plugs."""

import asyncio
import hashlib
import os

import pytest

from edwin_real import pages


class Web:
    """A pretend arm's page: says who it is, takes a file, echoes a websocket."""

    def __init__(self, name):
        self.name, self.got, self.server = name, "", None

    async def start(self):
        self.server = await asyncio.start_server(self.answer, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def answer(self, r, w):
        head = (await r.readuntil(b"\r\n\r\n")).decode()
        body = self.name.encode()
        if head.startswith("POST"):
            n = int(head.lower().split("content-length: ")[1].split("\r\n")[0])
            self.got = hashlib.sha256(await r.readexactly(n)).hexdigest()
        elif "Upgrade: websocket" in head:
            w.write(b"HTTP/1.1 101 Switching Protocols\r\n\r\n")
            while data := await r.read(100):
                w.write(self.name.encode() + b" heard " + data)
            w.close()
            return
        w.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
        await w.drain()
        w.close()


async def ask(port, text, body=b""):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(text.encode() + body)
    await w.drain()
    out = await asyncio.wait_for(r.read(), 20)
    w.close()
    return out.decode()


@pytest.fixture
def two(monkeypatch, free_ports=(18003, 18004)):
    """Arms 3 and 4; ``here``: which of them has its plug in."""
    webs = {3: Web("arm three"), 4: Web("arm four")}
    here = {3, 4}
    ps = [pages.Page(n, f"SERIAL{n}", f"1-{n}", ("admin", "word"), port) for n, port in zip((3, 4), free_ports)]

    async def to_arm(self):
        if self.seat not in here:
            raise OSError("its USB plug isn't there")
        return await asyncio.open_connection("127.0.0.1", webs[self.seat].port)

    monkeypatch.setattr(pages.Page, "to_arm", to_arm)

    def go(what):
        async def all_():
            for x in webs.values():
                await x.start()
            await pages.serve(ps)
            return await asyncio.wait_for(what(), 60)
        return asyncio.run(all_())

    return webs, here, go


GET = "GET {} HTTP/1.1\r\nHost: localhost\r\n\r\n"


def test_each_address_is_its_own_arm(two):
    _, _, go = two

    async def what():
        return await asyncio.gather(*(ask(p, GET.format("/monitoring?robotPort=1")) for p in (18003, 18004) * 10))

    out = go(what)
    assert [x.endswith("arm three") for x in out] == [True, False] * 10 and all("arm" in x for x in out)


def test_the_bare_address_says_which_arm_and_sends_the_page_to_its_port(two):
    _, here, go = two
    here.clear()                                                               # it doesn't need the arm for that
    t = go(lambda: ask(18003, GET.format("/")))
    assert "<title>ARM 3</title>" in t and "SERIAL3" in t
    assert 'src="/?robotPort=18003&username=admin&password=word"' in t


def test_a_login_the_page_would_misread_is_left_for_the_person():
    assert b"password" not in pages.Page(1, "S", "1-1", ("admin", "a&b")).frame()
    assert b"robotPort=8001" in pages.Page(1, "S", "1-1", None).frame()


def test_a_big_file_arrives_whole_at_both_at_once(two):
    webs, _, go = two
    files = {3: os.urandom(30_000_000), 4: os.urandom(30_000_000)}
    head = "POST /uploadUpdateFile HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n"

    async def what():
        return await asyncio.gather(*(ask(18000 + n, head.format(len(f)), f) for n, f in files.items()))

    assert all("200 OK" in x for x in go(what))
    assert {n: hashlib.sha256(f).hexdigest() for n, f in files.items()} == {n: w.got for n, w in webs.items()}


def test_a_websocket_goes_both_ways_until_the_browser_leaves(two):
    _, _, go = two

    async def what():
        r, w = await asyncio.open_connection("127.0.0.1", 18004)
        w.write(b"GET /websocket HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n\r\n")
        out = [await r.readuntil(b"\r\n\r\n")]
        for x in (b"one", b"two"):
            w.write(x)
            out.append(await asyncio.wait_for(r.read(100), 5))
        w.close()
        return out

    assert go(what)[1:] == [b"arm four heard one", b"arm four heard two"]


def test_an_arm_that_restarts_comes_back(two):
    _, here, go = two

    async def what():
        a = await ask(18003, GET.format("/x"))
        here.discard(3)
        b = await ask(18003, GET.format("/x"))
        here.add(3)
        return a, b, await ask(18003, GET.format("/x"))

    a, b, c = go(what)
    assert "arm three" in a and "arm three" in c
    assert b.startswith("HTTP/1.1 503") and "arm 3 doesn't answer" in b

"""``./edwin llm``: a server of a few lines in the place of llama.cpp's."""

import os
import socket
import sys

import pytest

import edwin_real.__main__ as main
from edwin_real import free_llm
from fourarms import llm

linux = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="it runs on the robots' PC: Linux")
SERVER = """#!{python}
import http.server, sys, time
if "{how}" == "broken": print("no card here"); sys.exit(3)
class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status": "ok"}}')
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Page).serve_forever()
"""


@pytest.fixture
def place(tmp_path, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    monkeypatch.setenv("EDWIN_REAL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(free_llm, "PORT", port)
    for f in (free_llm.answers, free_llm.start):
        monkeypatch.setattr(f, "__defaults__", tuple(port if d == 8098 else d for d in f.__defaults__))
    return tmp_path


def server(place, how: str = ""):
    here = place / "llm" / free_llm.BUILD
    here.mkdir(parents=True)
    (here / "llama-server").write_text(SERVER.format(python=sys.executable, how=how))
    os.chmod(here / "llama-server", 0o755)
    for f in (free_llm.MODEL, free_llm.EYES):
        (place / "llm" / f).write_text("")


def test_its_lines_are_added_once_and_nobody_elses_change(place):
    path = free_llm.written()
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n[mine]\nserver = openai\naddress = http://127.0.0.1:1/v1\nname = x\nprice = free\n")
    before = open(path, encoding="utf-8").read()
    assert free_llm.written() == path and open(path, encoding="utf-8").read() == before and before.count("[qwen]") == 1
    m = llm.model("qwen", path)
    assert m.is_free and m.called == "Qwen3-VL 4B" and llm.model("mine", path).name == "x"


def test_it_says_what_is_missing(place, capsys):
    assert main.main(["llm"]) == 1 and "get_llm.sh" in capsys.readouterr().out
    assert main.main(["llm", "stop"]) == 0 and "It isn't on." in capsys.readouterr().out


@pytest.mark.parametrize("line", ["turn ask 4 --model qwen", "play connect5 --team qwen --go"])
def test_a_turn_and_a_game_say_that_it_is_not_on(place, line):
    """Before any arm is connected."""
    path = free_llm.written()
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("127.0.0.1:8098", f"127.0.0.1:{free_llm.PORT}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    with pytest.raises(SystemExit, match="Qwen3-VL 4B isn't on. To start it: ./edwin llm"):
        main.main(line.split())


@linux
def test_it_starts_and_ends(place, capsys):
    server(place)
    try:
        assert main.main(["llm"]) == 0 and "It's on, after" in capsys.readouterr().out and free_llm.answers()
        assert main.main(["llm"]) == 0 and "is on already" in capsys.readouterr().out
    finally:
        assert main.main(["llm", "stop"]) == 0
    assert "It's off" in capsys.readouterr().out and not free_llm.answers()


@linux
def test_it_says_why_it_does_not_start(place, capsys):
    server(place, "broken")
    assert main.main(["llm"]) == 1 and "no card here" in capsys.readouterr().out

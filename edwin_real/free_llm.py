"""A free LLM that reads pictures, on this computer's own card: for the first turns, before one with a price.

    ./edwin llm                          # starts it, waits until it answers
    ./edwin turn ask 4 --model qwen      # its name in home/models.ini, written there the first time
    ./edwin llm stop                     # ends it: the card is free again

What it needs lies in ``llm/`` beside the home folder. ``edwin_real/franka2/get_llm.sh`` fetches it once: llama.cpp (MIT) and Qwen3-VL (Apache 2.0), 3 GB,
each file checked against its maker's checksum. Only this computer can ask it. A turn asks first and moves after, so it never thinks while an arm moves.
"""

from __future__ import annotations

import configparser
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request

from edwin_real import home_folder

PORT, BUILD = 8098, "llama-b13876"
NAME, MODEL, EYES, CALLED = "qwen", "4b.gguf", "4b-eyes.gguf", "Qwen3-VL 4B"
UP = 180.0                 # s: the most it may take to start
SECTION = f"""
# The free one on this computer's card: ./edwin llm starts it
[{NAME}]
server = openai
address = http://127.0.0.1:{PORT}/v1
name = Qwen3-VL-4B-Instruct
see = picture
price = free
called = {CALLED}
limit = 300
revision = Q4_K_M
temperature = 0.7
"""


def folder() -> str:
    return os.environ.get("EDWIN_LLM") or os.path.join(os.path.dirname(os.path.abspath(home_folder())), "llm")


def address() -> str:
    return f"http://127.0.0.1:{PORT}/v1"


def _note() -> str:
    return os.path.join(home_folder(), "llm.json")


def answers(port: int = PORT) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except (OSError, ValueError):
        return False


def written() -> str:
    """Its lines in ``home/models.ini``, added once. Gives back the file."""
    from fourarms.board import HERE

    path = os.path.join(home_folder(), "models.ini")
    if not os.path.exists(path):
        os.makedirs(home_folder(), exist_ok=True)
        shutil.copyfile(os.path.join(HERE, "models.example.ini"), path)
    known = configparser.ConfigParser(interpolation=None)
    known.read(path, encoding="utf-8")
    if NAME not in known:
        with open(path, "a", encoding="utf-8") as f:
            f.write(SECTION)
    return path


def models_file(name: str) -> str:
    """The models file a command reads: the one that was named, else ``models.ini`` of this folder, else the home folder's."""
    at_home = os.path.join(home_folder(), "models.ini")
    return at_home if name == "models.ini" and not os.path.exists(name) and os.path.exists(at_home) else name


def must_be_on(s):
    """Somebody's turn is this computer's free LLM's, and it isn't on: said before any arm is connected. ``s``: ``fourarms.settings.Settings``."""
    from fourarms import llm
    from fourarms.players import free_player

    for name in dict.fromkeys(s.members):
        if free_player(name) is None and (m := llm.model(name, s.models)).address == address() and not answers():
            raise SystemExit(f"NO: {m.called} isn't on. To start it: ./edwin llm")


def start(say=print, port: int = PORT) -> int:
    path = written()
    use = f"To use it: --model {NAME} (its lines are in {path}). ./edwin llm stop ends it."
    if answers(port):
        say(f"{CALLED} is on already. {use}")
        return 0
    here = folder()
    program, model, eyes = os.path.join(here, BUILD, "llama-server"), os.path.join(here, MODEL), os.path.join(here, EYES)
    missing = [x for x in (program, model, eyes) if not os.path.exists(x)]
    if missing:
        say(f"NO: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. To fetch what it needs, once (3 GB): bash edwin_real/franka2/get_llm.sh")
        return 1
    os.makedirs(os.path.join(home_folder(), "logs"), exist_ok=True)
    log = os.path.join(home_folder(), "logs", "llm.txt")
    with open(log, "w", encoding="utf-8") as f:                  # all of it on the card; one question at a time
        p = subprocess.Popen([program, "-m", model, "--mmproj", eyes, "-ngl", "99", "-c", "8192", "-np", "1", "--image-max-tokens", "1024", "--cache-ram", "0",
                              "--host", "127.0.0.1", "--port", str(port)], stdout=f, stderr=f, stdin=subprocess.DEVNULL, start_new_session=True)
    with open(_note(), "w", encoding="utf-8") as f:
        json.dump({"pid": p.pid, "port": port}, f)
    say(f"Starting {CALLED} on this computer's card...")
    t0 = time.time()
    while not answers(port):
        if p.poll() is not None or time.time() - t0 > UP:
            p.terminate()
            with open(log, encoding="utf-8", errors="replace") as f:
                end = [x.rstrip() for x in f][-8:]
            say("NO: it didn't start. The last it said, in " + log + ":\n   " + "\n   ".join(end))
            return 1
        time.sleep(0.3)
    say(f"It's on, after {time.time() - t0:.0f} s. {use}")
    return 0


def stop(say=print) -> int:
    try:
        with open(_note(), encoding="utf-8") as f:
            pid = int(json.load(f)["pid"])
        with open(f"/proc/{pid}/cmdline", encoding="utf-8") as f:
            ours = "llama-server" in f.read()
    except (OSError, ValueError, KeyError):
        ours = False
    if not ours:
        say("It isn't on." if not answers() else f"Something answers at port {PORT} that ./edwin llm didn't start: it's left alone")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not os.path.exists(f"/proc/{pid}") or not answers():
            break
        time.sleep(0.1)
    os.remove(_note())
    say("It's off: the card is free again.")
    return 0

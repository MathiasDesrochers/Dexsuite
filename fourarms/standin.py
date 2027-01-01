"""A server that speaks like OpenAI's and like Anthropic's, on this computer, with nothing behind it: to try a run for nothing, and to see what the
code does when a server misbehaves. ``python -m fourarms stand-in`` starts it; what it does is the model's name:

    good       a valid move, any one                       wrong      a move that doesn't exist, then a valid one when it's asked again
    cut        stops in the middle, for its limit          empty      an answer with nothing in it
    chatty     words, no move                              refuses    says no, as a company's filter does
    slow       takes its time (``--slow`` seconds)         busy       "too many requests" twice, then a valid move
    broken     500 twice, then a valid move                html       a page instead of JSON, twice, then a valid move
    hangs up   cuts the line twice, then a valid move      down       always "too busy"
    no key     says the key is wrong                       mixed      one of the first nine, each time another
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ONCE = ("good", "wrong", "cut", "empty", "chatty", "slow", "busy", "broken", "html")
PLATES = ("circle", "triangle", "star", "heart", "near left", "near right", "far left", "far right")


class Standin(ThreadingHTTPServer):
    """``asked``: every request it got, as (path, headers, body)."""

    daemon_threads = True

    def __init__(self, port: int = 0, slow: float = 5.0, seed: int = 0):
        super().__init__(("127.0.0.1", port), Handler)
        self.slow, self.rng, self.lock, self.asked, self.count = slow, random.Random(seed), threading.Lock(), [], Counter()

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.shutdown()
        self.server_close()


def words(body: dict) -> str:
    """All that a request tells."""
    out = [body.get("system", "")]
    for m in body["messages"]:
        c = m["content"] if m["role"] != "assistant" else ""
        out += [c] if isinstance(c, str) else [p["text"] for p in c if p["type"] == "text"]
    return "\n".join(out)


def move(body: dict, rng: random.Random) -> str:
    last = body["messages"][-1]["content"]
    last = last if isinstance(last, str) else last[-1]["text"]
    said = words(body)
    if '"line"' in last:
        return json.dumps({"line": "row 1" if "row 1" in said else "line A"})
    if '"plate"' in said:
        return json.dumps({"plate": rng.choice([p for p in PLATES if re.search(rf"\b{p}\b", said)])})
    if '"cell"' in said:
        return json.dumps({"cell": rng.choice("ABCDE") + rng.choice("12345")})
    return json.dumps({"row": rng.randint(1, 5), "column": rng.randint(1, 5)})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def out(self, code: int, data: bytes, kind="application/json", **head):
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(data), **head}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        claude = self.path.endswith("/messages")
        name = body["model"]
        with s.lock:
            s.asked.append((self.path, dict(self.headers), body))
            do = s.rng.choice(ONCE) if name == "mixed" else name
            s.count[name] += 1
            third = s.count[name] % 3 == 0
            say = move(body, s.rng)
        error = lambda code, what, **head: self.out(code, json.dumps({"type": "error", "error": {"type": what, "message": what}}).encode(), **head)
        if do == "slow":
            time.sleep(s.slow)
        if do == "down" or (do == "busy" and (name == "mixed" or not third)):
            return error(429, "rate_limit_error", retry_after=0)
        if do == "broken" and (name == "mixed" or not third):
            return error(500, "api_error")
        if do == "html" and (name == "mixed" or not third):
            return self.out(200, b"<html><body>Bad gateway</body></html>", "text/html")
        if do == "hangs up" and not third:
            self.close_connection = True
            return self.connection.close()
        if do == "no key":
            return error(401, "wrong key: " + (self.headers.get("x-api-key") or self.headers.get("Authorization") or "none"))
        end = "stop"
        if do == "wrong" and len(body["messages"]) < (3 if claude else 4):
            say = json.dumps({"row": 6, "column": 0, "cell": "F9", "plate": "moon"})
        elif do == "cut":
            say, end = "I look at the board and I see that", "length"
        elif do == "empty":
            say = ""
        elif do == "chatty":
            say = "I would like the middle."
        elif do == "refuses":
            say, end = "", "refusal"
        t_in, t_out = len(words(body)) // 4 + 1200 * json.dumps(body).count("image/png"), len(say) // 4 + 1
        if claude:
            stop = {"stop": "end_turn", "length": "max_tokens", "refusal": "refusal"}[end]
            out = {"id": "msg_0", "type": "message", "role": "assistant", "model": name, "content": [{"type": "text", "text": say}] if say else [],
                   "stop_reason": stop, "usage": {"input_tokens": t_in, "output_tokens": t_out}}
        else:
            message = {"role": "assistant", "content": say} if end != "refusal" else {"role": "assistant", "content": None, "refusal": "I can't help with that."}
            out = {"id": "chat-0", "object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": "stop" if end == "refusal" else end}],
                   "usage": {"prompt_tokens": t_in, "completion_tokens": t_out}}
        self.out(200, json.dumps(out).encode())


def serve(port: int, slow: float) -> None:
    with Standin(port, slow) as s:
        print(f"The stand-in listens at {s.address}. Ctrl+C ends it.\nThe model's name says what it does:{__doc__.split('name:', 1)[1]}")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


__all__ = ["Standin", "serve"]

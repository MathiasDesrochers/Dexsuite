"""A whole paid run, up to the call: ``python -m edwin_game.run ... --dry-run``.

The real Anthropic client builds every request (its own checks, headers and JSON) and hands it to a transport inside this
process instead of the network: nothing leaves the machine, nothing is paid, the key file is never opened. The transport
checks what the API would refuse (a picture's format, sizes and count) and answers a move picked at random from the
request's own list. So the logs, the retries, the pictures and the budget are the real run's.

Its token counts are ESTIMATES, so the run's dollars are too:
- text in: 1.77 characters a token (S4's Connect Four with the board in view, Haiku 5.5, 23 Dec 2026; ledger);
- a picture in: ceil(width / 28) x ceil(height / 28), at most 4,784 (``spend.PICTURE_MAX_TOKENS``' source);
- out: 1,101 tokens an answer, thinking included (the same game's mean). No answer from a picture has ever been measured.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
import struct

CHARS_PER_TOKEN, TOKENS_OUT, SECONDS = 1.77, 1101, 6.2           # SECONDS: that game's mean time for an answer
MAX_PICTURE_MB, MAX_PICTURE_PX = 5, 8000


def picture_tokens(w: int, h: int) -> int:
    from edwin_game.spend import PICTURE_MAX_TOKENS

    return min(PICTURE_MAX_TOKENS, math.ceil(w / 28) * math.ceil(h / 28))


def tokens_in(body: dict) -> int:
    """The request's estimated input tokens; an error for a picture the API wouldn't take."""
    n, chars = 0, len(json.dumps(body.get("tools", []))) + len(body.get("system", ""))
    for m in body["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]:
            if b["type"] != "image":
                chars += len(b.get("text") or b.get("content") or json.dumps(b.get("input", "")))
                continue
            raw = base64.standard_b64decode(b["source"]["data"])
            if b["source"]["media_type"] != "image/png" or raw[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("the dry run reads PNG pictures only")
            w, h = struct.unpack(">II", raw[16:24])
            if len(b["source"]["data"]) > MAX_PICTURE_MB * 1024 * 1024 or max(w, h) > MAX_PICTURE_PX:
                raise ValueError(f"a picture of {w} x {h}, {len(raw)} bytes: the API takes {MAX_PICTURE_MB} MB, {MAX_PICTURE_PX} px")
            n += picture_tokens(w, h)
    return n + round(chars / CHARS_PER_TOKEN)


def answer(body: dict, rng) -> dict:
    """The tool call: a listed move, or for the reading check a made-up board."""
    tool = body["tools"][0]
    props = tool["input_schema"]["properties"]
    if tool["name"] == "say_board":
        whose = props["pieces"]["items"]["properties"]["whose"]["enum"]
        return {"pieces": [{"place": "nowhere", "whose": rng.choice(whose)}]}
    first = body["messages"][0]["content"]
    text = first if isinstance(first, str) else first[-1]["text"]
    piece, to = rng.choice(re.findall(r"^- (.+) -> (.+)$", text, re.M))
    out = {"piece": piece, "to": to}
    for who in ("arm", "player"):
        if who in props:
            out[who] = props[who]["enum"][0]
    if "why" in props:
        out["why"] = "A dry run: picked at random."
    return out


ODD = {"ok": "a listed move", "taken": "the place this arm took last (refused)", "silent": "words and no move",
       "garbled": "a move whose words mean nothing", "empty": "a move with nothing in it", "cut": "cut off at max_tokens",
       "timeout": "no answer: the call times out"}


def make_client(seed: int = 0, seen=None, answers=()):
    """The real client over a transport that answers here. ``seen(body)``: called with every request (the tests).
    ``answers``: what the first calls get, one of ``ODD`` each; the calls after them are "ok"."""
    import anthropic

    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    rng, count, last = random.Random(seed), [0], {}
    if set(answers) - set(ODD):
        raise ValueError(f"answers: {' | '.join(ODD)}")

    def handle(request):
        body = json.loads(request.content)
        if seen:
            seen(body)
        count[0] += 1
        try:
            n = tokens_in(body)
        except ValueError as e:
            return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
        how = answers[count[0] - 1] if count[0] <= len(answers) else "ok"
        if how == "timeout":
            raise httpx.ReadTimeout("dry run: no answer", request=request)
        who, inp, stop = body.get("system", ""), {}, "tool_use"              # the system text is one seat's own
        if how == "taken":
            if who not in last:
                raise ValueError("dry answers: 'taken' needs a move of the same arm before it")
            inp = {**answer(body, rng), "to": last[who]["to"]}
        elif how == "garbled":
            inp = {**answer(body, rng), "to": "the middle one, I think"}
            inp.update({who: "mine" for who in ("arm", "player") if who in inp})
        elif how != "empty":
            inp = answer(body, rng)
            if how == "ok":
                last[who] = inp
        content = [{"type": "tool_use", "id": f"toolu_dry_{count[0]}", "name": body["tools"][0]["name"], "input": inp}]
        if how == "silent":
            content, stop = [{"type": "text", "text": "I would rather wait and see what the others do."}], "end_turn"
        elif how == "cut":
            content, stop = [], "max_tokens"
        return httpx.Response(200, headers={"request-id": f"dry_{count[0]}"}, json={
            "id": f"msg_dry_{count[0]}", "type": "message", "role": "assistant", "model": body["model"],
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": n, "output_tokens": TOKENS_OUT}})

    return anthropic.Anthropic(api_key="dry-run", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(handle)))

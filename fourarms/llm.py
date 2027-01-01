"""The calls to LLMs. One way for every server that speaks like OpenAI's (vLLM, llama.cpp, Ollama, LM Studio, OpenAI itself), one for Anthropic's.

A model is a few lines in ``models.ini`` (``python -m fourarms models --new`` writes one with examples). Nothing here needs a company's library:
a call is one HTTPS request, so what's sent is exactly what the log says.

What a call can end in:
    an answer               good or bad, also an empty one, a cut one, a refusal: the game goes on by its rules
    a server that's busy    tried again, later and later, up to ``patience`` times. Then the game is stopped, never lost
    a server that says no   (a wrong key, a wrong name, a request it can't read): the run stops and says what the server said
    no money left           the run stops before the call
"""

from __future__ import annotations

import base64
import configparser
import http.client
import io
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from fourarms.board import HERE
from fourarms.log import NOT_KNOWN
from fourarms.players import FREE, Player, Reply

EXAMPLES = os.path.join(HERE, "models.example.ini")
KNOWN = ("server", "address", "name", "key", "see", "price", "called", "limit", "limit_as", "version", "revision", "picture_tokens")
AGAIN = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
BIGGEST = 20_000_000                                        # bytes of a reply. More isn't an answer


def stop(reason: str, why: str, whole: bool = False):
    from fourarms.play import Stop

    return Stop(reason, why, whole)


# ---------------------------------------------------------------------- a model
@dataclass
class Model:
    """One section of the models file. ``extra``: every line this file doesn't know goes into the request as it is."""

    id: str
    server: str                                             # openai or anthropic: how it's spoken to
    address: str
    name: str                                               # its name at that address
    key: str = ""                                           # the NAME of the environment variable that holds the key
    see: str = "picture"                                    # words: it gets the same view in words, also when the others get pictures
    price: tuple[float, float] | None = None                # US dollars for a million tokens, in and out. None: free
    called: str = ""                                        # what the others are told, and what the tables say
    limit: int = 4000                                       # tokens an answer may have, its thinking included
    limit_as: str = ""
    version: str = "2026-10-21"                             # Anthropic's API version
    revision: str = NOT_KNOWN                               # a checkpoint's own mark, if you know it
    picture_tokens: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def is_free(self) -> bool:
        return self.price is None

    @property
    def url(self) -> str:
        return self.address.rstrip("/") + ("/messages" if self.server == "anthropic" else "/chat/completions")

    def cost(self, tokens_in: float, tokens_out: float) -> float:
        return 0.0 if self.price is None else (tokens_in * self.price[0] + tokens_out * self.price[1]) / 1e6

    def secret(self) -> str:
        """The key itself. It goes into the request's head and nowhere else."""
        if not self.key:
            return ""
        if not (v := os.environ.get(self.key, "").strip()):
            raise SystemExit(f"{self.id}: the environment variable {self.key} is empty. It must hold the key")
        return v


def model(name: str, path: str) -> Model:
    """A model by its section's name."""
    found = models(path)
    if name not in found:
        raise SystemExit(f"{name}: no free player has this name ({', '.join(FREE)}), and {path} has no [{name}]"
                         + (f". It has: {', '.join(found)}" if found else f". There's no {path} yet: python -m fourarms models --new"))
    return found[name]


def models(path: str) -> dict[str, Model]:
    ini = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(" #", " ;"))
    ini.optionxform = str
    ini.read(path, encoding="utf-8-sig")
    out = {}
    for name in ini.sections():
        d = {k.strip(): v.strip() for k, v in ini[name].items()}
        bad = lambda why: SystemExit(f"{path}, [{name}]: {why}")
        if d.get("server") not in ("openai", "anthropic"):
            raise bad("server is openai (vLLM, llama.cpp, Ollama, OpenAI) or anthropic")
        if not d.get("name"):
            raise bad("name is missing: the model's name at that server")
        if (key := d.get("key", "")) and not re.fullmatch(r"[A-Z][A-Z0-9_]{2,60}", key):
            raise bad("key is the NAME of an environment variable, in capitals, like OPENAI_API_KEY. Never put the key itself in a file")
        address = d.get("address") or {"anthropic": "https://api.anthropic.com/v1", "openai": ""}[d["server"]]
        at = urllib.parse.urlsplit(address)
        if at.scheme not in ("http", "https") or not at.hostname:
            raise bad("address is missing, like http://localhost:8000/v1")
        if at.username or at.password or at.query:
            raise bad("no login and no key in the address: use key")
        if d.get("see", "picture") not in ("picture", "words"):
            raise bad("see is picture or words")
        if "price" not in d:
            raise bad("price is missing: 'free', or two numbers, US dollars for a million tokens in and out")
        try:
            price = None if d["price"].lower() == "free" else tuple(float(x) for x in d["price"].replace(",", " ").split())
            if price is not None and (len(price) != 2 or min(price) < 0):
                raise ValueError
        except ValueError:
            raise bad("price is 'free', or two numbers, US dollars for a million tokens in and out") from None
        extra = {}
        for k, v in d.items():
            if k not in KNOWN:
                try:
                    extra[k] = json.loads(v)
                except ValueError:
                    extra[k] = v
        if clash := {"messages", "model", "stream", "system", "n"} & set(extra):
            raise bad(f"{', '.join(sorted(clash))} can't be set here")
        limit_as = d.get("limit_as") or ("max_completion_tokens" if at.hostname == "api.openai.com" else "max_tokens")
        try:
            numbers = {"limit": int(d.get("limit", 4000)), "picture_tokens": int(d.get("picture_tokens", 0))}
        except ValueError:
            raise bad("limit and picture_tokens are whole numbers") from None
        out[name] = Model(name, d["server"], address, d["name"], key, d.get("see", "picture"), price, d.get("called", d["name"]),
                          limit_as=limit_as, version=d.get("version", Model.version), revision=d.get("revision", NOT_KNOWN), extra=extra, **numbers)
    return out


# ---------------------------------------------------------------------- money
class Money:
    """The run's limit. A call first sets aside the most it could cost; if that doesn't fit, it isn't made."""

    def __init__(self, budget: float):
        self.budget, self.spent, self.aside, self.calls, self.lock = budget, 0.0, 0.0, 0, threading.Lock()
        self.a_picture: dict[str, float] = {}               # {model: the most tokens a picture has cost so far}

    def take(self, most: float) -> None:
        with self.lock:
            if most > 0 and self.spent + self.aside + most > self.budget + 1e-12:
                raise stop(f"the next call could cost ${most:.4f}, ${self.spent:.4f} is spent" + (f", ${self.aside:.4f} is set aside" if self.aside else "")
                           + f", and the limit is ${self.budget:g}", "budget", True)
            self.aside += most
            self.calls += 1

    def give(self, most: float, spent: float) -> None:
        with self.lock:
            self.aside = max(0.0, self.aside - most)
            self.spent += spent


def text_tokens(messages) -> int:
    """Never too few: a token is 3 to 4 letters of English, this counts 2.5."""
    return math.ceil(sum(len(m["text"]) for m in messages) / 2.5) + 50


def picture_tokens(m: Model, money: Money) -> float:
    """The most one picture may cost: what the file says, what it has cost so far, or before the first one a lot."""
    if m.picture_tokens:
        return m.picture_tokens
    return money.a_picture.get(m.id, 5_000 if m.server == "anthropic" else 40_000)


# ---------------------------------------------------------------------- one request
def png(image) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG")
    return out.getvalue()


def request(m: Model, messages: list[dict]) -> dict:
    """The body of a call. ``messages``: [{"role": system, user or assistant, "text", "png"}]."""
    def content(x):
        if not x.get("png"):
            return x["text"]
        data = base64.b64encode(x["png"]).decode()
        picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}} if m.server == "anthropic" else \
                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
        return [picture, {"type": "text", "text": x["text"]}]

    said = [{"role": x["role"], "content": content(x)} for x in messages if m.server == "openai" or x["role"] != "system"]
    body = {"model": m.name, m.limit_as if m.server == "openai" else "max_tokens": m.limit, "messages": said, **m.extra}
    if m.server == "anthropic":
        body["system"] = "\n\n".join(x["text"] for x in messages if x["role"] == "system")
    return body


class Busy(Exception):
    """Worth another try. ``after``: the seconds the server asked for. ``paid``: it may have done the work all the same."""

    def __init__(self, reason: str, why: str, after: float | None = None, paid: bool = False):
        super().__init__(reason)
        self.why, self.after, self.paid = why, after, paid


class _Stay(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key to another address."""

    def redirect_request(self, *_):
        return None


OPEN = urllib.request.build_opener(_Stay)
HOME = urllib.request.build_opener(_Stay, urllib.request.ProxyHandler({}))         # this computer: no proxy


def send(m: Model, body: dict, wait: float) -> tuple[dict, dict]:
    """(the server's JSON, its headers). ``Busy`` or ``Stop`` otherwise. No message ever holds the key."""
    secret = m.secret()
    hide = lambda text: re.sub(r"\s+", " ", (text.replace(secret, "[key]") if secret else text))[:400].strip()
    head = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "fourarms"}
    if m.server == "anthropic":
        head["anthropic-version"] = m.version
        if secret:
            head["x-api-key"] = secret
    elif secret:
        head["Authorization"] = f"Bearer {secret}"
    ask = urllib.request.Request(m.url, json.dumps(body).encode(), head, method="POST")
    end = time.monotonic() + wait
    here = urllib.parse.urlsplit(m.address).hostname in ("localhost", "127.0.0.1", "::1")

    def all_of(r) -> bytes:
        got = b""
        while part := r.read1(65536):
            got += part
            if time.monotonic() > end:
                raise TimeoutError
            if len(got) > BIGGEST:
                raise Busy(f"{m.id}: the reply is bigger than {BIGGEST // 1_000_000} MB", "server", paid=True)
        return got

    try:
        with (HOME if here else OPEN).open(ask, timeout=wait) as r:
            raw, headers = all_of(r), dict(r.headers)
    except urllib.error.HTTPError as e:
        try:
            said = hide(e.read(5000).decode("utf-8", "replace"))
        except Exception:
            said = ""
        if e.code in AGAIN:
            after = e.headers.get("retry-after", "") if e.headers else ""
            raise Busy(f"{m.id}: the server said {e.code}. {said}", "busy" if e.code in (429, 503, 529) else "server",
                       float(after) if re.fullmatch(r"\d+(\.\d+)?", after) else None) from None
        what = {401: "the key isn't accepted", 403: "not allowed", 404: "no such address or model", 413: "the request is too big"}.get(e.code, "it can't use this request")
        raise stop(f"{m.id}: the server said {e.code}, {what}. {said}", "settings", True) from None
    except (TimeoutError, OSError, http.client.HTTPException) as e:
        never, why = isinstance(e, urllib.error.URLError), getattr(e, "reason", e)         # never: it didn't get there
        if isinstance(why, TimeoutError):
            raise Busy(f"{m.id}: no answer in {wait:g} seconds", "timeout", paid=not never) from None
        raise Busy(f"{m.id}: {'no server at ' + m.address if never else 'the line was cut'} ({hide(str(why)) or type(why).__name__})", "server", paid=not never) from None
    try:
        got = json.loads(raw)
        if not isinstance(got, dict):
            raise ValueError
    except ValueError:
        raise Busy(f"{m.id}: the server's reply isn't JSON: {hide(raw[:200].decode('utf-8', 'replace'))!r}", "server", paid=True) from None
    return got, headers


def number(v) -> int | None:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None


def understand(m: Model, got: dict) -> dict:
    """The parts of a reply that count: text, cut, end, model, tokens in and out (None: the server doesn't say)."""
    use = got.get("usage") if isinstance(got.get("usage"), dict) else {}
    try:
        if m.server == "anthropic":
            text = "".join(p.get("text", "") for p in got["content"] if p.get("type") == "text")
            end, thought = got.get("stop_reason"), "\n".join(p.get("thinking", "") for p in got["content"] if p.get("type") == "thinking")
            t_in = number(use.get("input_tokens"))
            if t_in is not None:
                t_in += sum(number(use.get(k)) or 0 for k in ("cache_creation_input_tokens", "cache_read_input_tokens"))
            t_out, cut = number(use.get("output_tokens")), end in ("max_tokens", "model_context_window_exceeded")
        else:
            one = got["choices"][0]
            say, end = one["message"], one.get("finish_reason")
            text = say.get("content") or ""
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            if not text and say.get("refusal"):
                text, end = str(say["refusal"]), "refusal"
            thought = say.get("reasoning_content") or say.get("reasoning") or ""
            t_in, t_out, cut = number(use.get("prompt_tokens")), number(use.get("completion_tokens")), end == "length"
        if not isinstance(text, str):
            raise TypeError
    except (KeyError, IndexError, TypeError, AttributeError):
        raise Busy(f"{m.id}: the reply has no answer in it: {re.sub(chr(10), ' ', json.dumps(got))[:200]}", "server", paid=True) from None
    return {"text": text, "cut": cut, "end": str(end or NOT_KNOWN), "model": str(got.get("model") or NOT_KNOWN), "in": t_in, "out": t_out,
            "thought": thought if isinstance(thought, str) else ""}


# ---------------------------------------------------------------------- a player that asks a model
class LLMPlayer(Player):
    """``dry``: nothing is sent; a follower answers in its place, so that a dry run goes through a whole game."""

    free = False

    def __init__(self, seat: int, rng: random.Random, m: Model, settings, money: Money, dry: bool = False):
        super().__init__(seat, rng)
        self.m, self.s, self.money, self.dry = m, settings, money, dry
        self.called, self.sees = m.called, m.see
        self.served: set[str] = set()
        self.sum = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}
        self.stand_in = FREE["follower"](seat, rng) if dry else None

    def about(self) -> dict:
        m = self.m
        return {"name": m.name, "id": m.id, "revision": m.revision, "runtime": f"{m.server}-style server at {m.address}" + (f", API {m.version}" if m.server == "anthropic" else ""),
                "limits": {"tokens": m.limit, "seconds": self.s.wait, "tries": self.s.patience, "asked_again": self.s.ask_again}, "sent": m.extra,
                "price": "free" if m.is_free else list(m.price), "sees": m.see}

    def spent(self) -> dict:
        return dict(self.sum)

    def messages(self, turn, before) -> list[dict]:
        out = [{"role": "system", "text": turn.system}, {"role": "user", "text": turn.text}]
        if turn.image is not None:
            turn.png = turn.png or png(turn.image)
            out[1]["png"] = turn.png
        for said, told in before:
            out += [{"role": "assistant", "text": said.strip() or "(no answer)"}, {"role": "user", "text": told}]
        return out

    def say(self, turn, before=()) -> Reply:
        return self.call(self.messages(turn, before), turn)

    def which_line(self, turn, calls, question: str) -> tuple[str, dict]:
        """The demo's question, asked apart: the seat's own turn and answer, then the question. It's in no later turn."""
        r = self.call(self.messages(turn, [(calls[-1]["text"], question)]), None)
        return r.text, r.info

    def call(self, messages: list[dict], turn) -> Reply:
        m, words = self.m, text_tokens(messages)
        pictures = sum(1 for x in messages if x.get("png"))
        most = m.cost(words + pictures * picture_tokens(m, self.money), m.limit)
        if self.dry:
            self.money.take(0)
            text = self.stand_in.say(turn).text if turn is not None else ""
            self.sum["calls"] += 1
            return Reply(text, info={"dry": True, "letters": sum(len(x["text"]) for x in messages), "pictures": pictures, "most_usd": round(most, 6)})
        body, tries, start = request(m, messages), [], time.monotonic()
        for k in range(max(1, self.s.patience)):
            self.money.take(most)
            paid, got = 0.0, None
            try:
                raw, headers = send(m, body, self.s.wait)
                paid = most                                          # until the reply says better
                got = understand(m, raw)
                paid = m.cost(got["in"] if got["in"] is not None else words + pictures * picture_tokens(m, self.money), got["out"] if got["out"] is not None else m.limit)
            except Busy as e:
                paid = most if e.paid else 0.0
                tries.append(str(e))
                if k + 1 >= max(1, self.s.patience):
                    raise stop(f"{e} (tried {k + 1} times)", e.why) from None
                pause = min(60.0, max(e.after or 0, 2.0 ** k * PAUSE))
            finally:
                self.money.give(most, paid)
                self.sum["usd"] += paid
            if got is not None:
                break
            time.sleep(pause * (1 + 0.2 * random.random()))
        if pictures and got["in"]:
            with self.money.lock:
                was = self.money.a_picture.get(m.id, 0)
                self.money.a_picture[m.id] = max(was, 1.1 * max(0, got["in"] - sum(len(x["text"]) for x in messages) / 6))
        self.served.add(got["model"])
        self.sum["calls"] += 1
        self.sum["tokens_in"] += got["in"] or 0
        self.sum["tokens_out"] += got["out"] or 0
        info = {"seconds": round(time.monotonic() - start, 2), "end": got["end"], "model": got["model"], "tokens_in": NOT_KNOWN if got["in"] is None else got["in"],
                "tokens_out": NOT_KNOWN if got["out"] is None else got["out"], "usd": round(paid, 6)}
        if tries:
            info["tries"] = tries
        if got["thought"]:
            info["thought"] = got["thought"]
        return Reply(got["text"], got["cut"], info)


PAUSE = 1.0                                                 # seconds before the second try, then twice as long each time


# ---------------------------------------------------------------------- what a run would send
def dry_report(s, out: str, say=print) -> None:
    """After a dry run: how many calls, how much of what, and what it would cost."""
    from fourarms.log import games, read

    known, calls = {}, {}
    ran = games(out)
    for p in ran:
        log = read(p)
        seats = {x["seat"]: x["id"] for x in log if x["kind"] == "seat" and "id" in x}
        for x in log:
            for c in x.get("calls", ()) if x["kind"] == "turn" else ():
                if c.get("dry"):
                    calls.setdefault(seats[x["seat"]], []).append(c)
    if not calls:
        return say("Nobody would be called: this team has no LLM.")
    per = {"connect5": s.tries, "meeting": s.rounds * 4}[s.game]
    lo = hi = 0.0
    say(f"Nothing was sent. In {len(ran)} game{'s' * (len(ran) != 1)}, with a free player in every LLM's place:")
    for name, some in calls.items():
        m = known.setdefault(name, model(name, s.models))
        letters, pics = sum(c["letters"] for c in some), sum(c["pictures"] for c in some)
        t_in = letters / 4 + pics * (m.picture_tokens or 1_300)
        say(f"  {name} ({m.name} at {m.address}): {len(some)} calls, about {t_in:,.0f} tokens in"
            + (f" with {pics} pictures (about {m.picture_tokens or 1300:,} tokens each, some companies count many more)" if pics else ", no picture")
            + f", at most {m.limit:,} tokens out each")
        lo += m.cost(t_in, 300 * len(some))
        hi += m.cost(t_in, m.limit * len(some))
    if hi:
        most = sum(max(c["most_usd"] for c in some) for some in calls.values()) / len(calls) * per * (1 + s.ask_again) * s.games
        say(f"  Cost: ${lo:.4f} if an answer is 300 tokens, ${hi:.4f} if each one goes to its limit.")
        say(f"  If every game went to its very end and every answer had to be asked twice: at most ${most:.2f}. The run stops at budget=${s.budget:g}.")
    else:
        say("  Cost: nothing, these models are free.")
    say(f"What each LLM would get, word for word and picture by picture: python -m fourarms show {out}")


__all__ = ["LLMPlayer", "Model", "Money", "dry_report", "model", "models"]

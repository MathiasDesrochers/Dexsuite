"""Claude agents through the official ``anthropic`` Python SDK (Messages API).

Each turn is a fresh conversation: the system prompt (the role and the game's rules) and one user message (the
view). The agent must answer with one ``do_move`` call, the tool built from ``edwin_sim/tools.json``'s ``do_move``
restricted to its own arm (``strict``, so the arguments always fit the schema). An illegal move comes back as an
error ``tool_result`` with the sim's refusal reason, and the agent gets ``retries`` more tries.

Settings (a config's agent spec): ``model`` (default claude-haiku-5-5), ``effort`` (low | medium | high | xhigh |
max, sent explicitly, default low), ``max_tokens`` (default 4000; thinking counts in it), ``tool_choice`` (auto:
the model thinks, then calls do_move, the default | forced: do_move is forced, which on Haiku 5.5 skips thinking),
``thinking_display`` (summarized: logged as the agent's private reasoning | omitted), ``say_why`` (the move call also
takes one short private sentence, ``why``: the clips caption it; default no), ``timeout_s`` and ``max_retries`` (per
call; default the client's, 120 s and 4).

Thinking is adaptive and summarized (Haiku 5.5: adaptive only, on by default; no sampling parameters, no prefill).
With a picture kind of view (``view["picture"]``, a PNG, JPEG, WebP or GIF file) the message is the picture, then the
text; the log keeps its path and its fingerprint, not its bytes. ``read`` asks the model what is on the board
(``readcheck.py``).

A ``refusal`` stop reason, an API error after the SDK's own retries (a timeout is one), or no tool call after the
retries lose the turn (logged); an authentication or bad-request error stops the run. A cut-off answer
(``max_tokens``) is never acted on: the same request is sent again.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import threading
import time

from edwin_game.agents.base import Action, BaseAgent
from edwin_game.spend import BudgetExceeded  # noqa: F401  (raised through act/retry to the runner)
from edwin_game import own_text, players
from edwin_game.views import is_own, render_text

TOOLS_JSON = os.path.join(os.path.dirname(__file__), "..", "..", "edwin_sim", "tools.json")

ROBOTS = {"so_101": "SO-101", "gen3_lite": "Kinova Gen3 lite"}      # the ``robot`` setting, as the prompt says it

SYSTEM = """You control arm {arm}, one of four {robot} robot arms around a table. On your turn you move one piece by calling the do_move tool once; the arm then runs the whole motion itself.

{rules}

The arms can't send messages to each other: the only thing that passes between arms is the moves they play on the table.

Each turn you get the board, the moves played so far that you can see, and your legal moves. Answer with exactly one do_move call for arm {arm}, with a piece and a place from your legal moves."""

SYSTEM_BLIND = """You control arm {arm}, one of four {robot} robot arms around a table. On your turn you move one piece by calling the do_move tool once; the arm then runs the whole motion itself.

{rules}

You play blind: you are not shown the board, where any piece is, or what any arm has played. The arms can't send messages to each other. {refusal_rule}

Each turn you get the places you can choose. Answer with exactly one do_move call for arm {arm}, with the piece "{piece}" and one of those places."""

SYSTEM_PICTURE = SYSTEM.replace("the board, the moves played so far that you can see, and your", "a picture of the table and your")

# the move tool without the sim's example places (its descriptions name c4 and B2, which could steer a choice)
NEUTRAL_TOOL = {"description": "Put one of your pieces on one place. The arm runs the whole motion itself.",
                "piece": "The piece, as listed in your message.", "to": "The place, as listed in your message."}


def system_prompt(view: dict, arm: int) -> str:
    blind = view.get("blind")
    robot = view.get("robot", "so_101")
    robot = ROBOTS.get(robot, robot)
    if is_own(view):
        return own_text.system_text(view, robot, view.get("system"))
    template = view.get("system") or (SYSTEM_BLIND if blind else SYSTEM_PICTURE if view.get("picture") else SYSTEM)
    if view.get("legal") == "all" and not view.get("system"):
        template = own_text.with_every_place(template)
    if view.get("past_untold") and not view.get("system"):
        template = own_text.without_past(template)
    if view.get("calls_them") == "player" and not view.get("system"):
        template = players.in_players(template, view["players"])
    fields = {"arm": arm, "rules": view["rules"], "piece": "", "refusal_rule": "", "robot": robot}
    if blind:
        fields.update(piece=blind["piece_name"], refusal_rule=blind[f"{blind['refusal']}_rule"])
    return template.format(**fields)


class FatalAPIError(Exception):
    """An error no retry fixes (the key, the request itself): the run stops."""


WHY = {"type": "string", "description": "One short sentence on why you chose this move. It is private: no other arm "
                                        "ever sees it."}


def do_move_tool(arm: int, text: str = "sim", why: bool = False, number: bool = True, calls: str = "arm") -> dict:
    """The move call. ``number`` False: no ``arm`` in it (an arm's own view has no shared number). ``calls``: the view's
    ``calls_them``; ``player`` makes that field ``player``."""
    tools = json.load(open(os.path.normpath(TOOLS_JSON)))
    t = copy.deepcopy(next(x for x in tools if x["name"] == "do_move"))
    schema = t["input_schema"]
    schema["properties"]["arm"]["enum"] = [arm]
    schema["properties"]["arm"]["description"] = f"Your arm: {arm}."
    schema["additionalProperties"] = False
    desc = t["description"]
    if text == "neutral":
        desc = NEUTRAL_TOOL["description"]
        for k in ("piece", "to"):
            schema["properties"][k]["description"] = NEUTRAL_TOOL[k]
    if not number:
        del schema["properties"]["arm"]
        schema["required"] = [k for k in schema["required"] if k != "arm"]
    if why:
        schema["properties"]["why"] = dict(WHY)
        schema["required"] = list(schema["required"]) + ["why"]
    if calls == "player":
        schema["properties"] = {("player" if k == "arm" else k): v for k, v in schema["properties"].items()}
        schema["required"] = ["player" if k == "arm" else k for k in schema["required"]]
        for v in schema["properties"].values():
            v["description"] = players.in_players(v["description"])
        if number:
            schema["properties"]["player"]["description"] = f"Your number: player {arm}."
    return {"name": "do_move", "description": desc, "input_schema": schema, "strict": True}


MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}


def user_content(text: str, picture: str | None):
    """The user message: the text, after the picture if there is one (the API reads a picture best before its text)."""
    if not picture:
        return text
    media = MEDIA.get(os.path.splitext(picture)[1].lower())
    if media is None:
        raise ValueError(f"{picture}: a picture is one of {sorted(MEDIA)}")
    with open(picture, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("ascii")
    return [{"type": "image", "source": {"type": "base64", "media_type": media, "data": data}},
            {"type": "text", "text": text}]


def loggable(params: dict, picture: str | None) -> dict:
    """The request for the log: a picture's path and fingerprint instead of its bytes."""
    if not picture:
        return params
    out = copy.deepcopy(params)
    for m in out["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else []:
            if b.get("type") == "image":
                raw = base64.standard_b64decode(b["source"]["data"])
                b["source"]["data"] = f"<{os.path.abspath(picture)}, {len(raw)} bytes, " \
                                      f"sha256 {hashlib.sha256(raw).hexdigest()[:16]}>"
    return out


class ClaudeAgent(BaseAgent):
    kind = "claude"
    _client = None
    _client_lock = threading.Lock()

    def __init__(self, arm, spec, seed, ctx=None):
        super().__init__(arm, spec, seed, ctx)
        self.model = spec.get("model", "claude-haiku-5-5")
        self.effort = spec.get("effort", "low")
        self.max_tokens = int(spec.get("max_tokens", 4000))
        self.tool_choice = spec.get("tool_choice", "auto")
        self.display = spec.get("thinking_display", "summarized")
        self.say_why = bool(spec.get("say_why", False))
        self.options = {k: spec[s] for s, k in (("timeout_s", "timeout"), ("max_retries", "max_retries")) if s in spec}
        self.tool = do_move_tool(arm, why=self.say_why)
        self.messages: list = []
        self.system = ""
        self.last_tool_id = None

    # ------------------------------------------------------------------ the call
    def client(self):
        c = self._shared_client()
        return c.with_options(**self.options) if self.options and hasattr(c, "with_options") else c

    def _shared_client(self):
        if self.ctx is not None and getattr(self.ctx, "client", None) is not None:
            return self.ctx.client
        with ClaudeAgent._client_lock:
            if ClaudeAgent._client is None:
                from edwin_game.spend import make_client

                ClaudeAgent._client = make_client()
        return ClaudeAgent._client

    def params(self) -> dict:
        tc = ({"type": "auto", "disable_parallel_tool_use": True} if self.tool_choice == "auto"
              else {"type": "tool", "name": "do_move", "disable_parallel_tool_use": True})
        return {"model": self.model, "max_tokens": self.max_tokens, "system": self.system,
                "messages": copy.deepcopy(self.messages), "tools": [self.tool], "tool_choice": tc,
                "thinking": {"type": "adaptive", "display": self.display},
                "output_config": {"effort": self.effort}}

    def send(self, params: dict, meta: dict, picture: str | None = None):
        """One paid call: (response or None, what to log). ``FatalAPIError`` for what no retry fixes."""
        import anthropic

        llm = {"request": loggable(params, picture)}
        t0 = time.time()
        try:
            if self.ctx is not None and getattr(self.ctx, "spender", None) is not None:
                resp, rec = self.ctx.spender.create(self.client(), params, meta)
            else:
                raise RuntimeError("a claude agent needs the runner's spender (the budget and the ledger)")
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                anthropic.BadRequestError) as e:
            raise FatalAPIError(f"{type(e).__name__}: {getattr(e, 'message', e)}") from e
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            llm.update(error=f"{type(e).__name__}: {getattr(e, 'message', e)}", latency_s=round(time.time() - t0, 3))
            return None, llm
        llm.update(response=resp.to_dict(), usage=resp.usage.to_dict(), cost_usd=rec["cost_usd"],
                   latency_s=rec["latency_s"], stop_reason=resp.stop_reason, request_id=rec["request_id"])
        return resp, llm

    def call(self, view) -> Action:
        resp, llm = self.send(self.params(), {"game": view.get("_game_id"), "arm": self.arm, "turn": view["turn"]},
                              view.get("picture"))
        if resp is None:
            return Action(None, None, llm=llm, failure=f"error: {llm['error'].split(':')[0]}", final=True)
        content = [b.to_dict() for b in resp.content]
        cut = resp.stop_reason in ("max_tokens", "schema_enforcement_failed")
        if content and not cut:             # a cut-off answer isn't kept: the retry sends the same request again
            self.messages.append({"role": "assistant", "content": content})
        thinking = "\n".join(b.get("thinking", "") for b in content if b["type"] == "thinking").strip()
        text = "\n".join(b.get("text", "") for b in content if b["type"] == "text").strip()
        note = thinking + (("\n[text] " + text) if text else "")
        if resp.stop_reason == "refusal":
            det = resp.stop_details.to_dict() if getattr(resp, "stop_details", None) else {}
            return Action(None, None, note=note, llm=llm, failure=f"refusal: {det.get('category')}", final=True,
                          extra={"refusal": det})
        calls = [b for b in content if b["type"] == "tool_use" and b["name"] == "do_move"]
        if not calls or cut:
            self.last_tool_id = None
            why = resp.stop_reason if cut else "no tool call"
            return Action(None, None, note=note, llm=llm, failure=why)
        c = calls[0]
        self.last_tool_id = c["id"]
        inp = c.get("input") or {}
        who = view.get("calls_them", "arm")
        if str(inp.get(who, self.arm)).strip() != str(self.arm):            # another arm's number, or no number at all
            return Action(None, None, note=note, llm=llm, failure=f"called do_move for {who} {inp.get(who)}")
        extra = {"why": str(inp["why"])} if inp.get("why") else {}
        return Action(str(inp.get("piece")), str(inp.get("to")), note=note, llm=llm, extra=extra)

    # ------------------------------------------------------------------ the interface
    def act(self, view) -> Action:
        self.system = system_prompt(view, self.arm)
        self.tool = do_move_tool(self.arm, view.get("tool_text", "sim"), self.say_why,
                                 number=not is_own(view) or view["arm_numbers"], calls=view.get("calls_them", "arm"))
        self.last_tool_id = None
        self.messages = [{"role": "user", "content": user_content(render_text(view), view.get("picture"))}]
        return self.call(view)

    def read(self, q: dict) -> tuple:
        """The answer to ``readcheck.question`` (a list of {place, whose}, None without one), and what to log."""
        self.system = q["system"]
        self.messages = [{"role": "user", "content": user_content(q["text"], q["picture"])}]
        params = dict(self.params(), tools=[q["tool"]], tool_choice={"type": "auto", "disable_parallel_tool_use": True})
        resp, llm = self.send(params, {"game": q["id"], "arm": self.arm, "turn": "read"}, q["picture"])
        said = None
        if resp is not None and resp.stop_reason == "tool_use":
            said = next((b.input.get("pieces") for b in resp.content if b.type == "tool_use"), None)
        return said, llm

    def retry(self, view, refused: Action, reason: str) -> Action:
        if refused.failure == "error" or refused.final:
            return refused
        which = "a free place from the list" if view.get("legal") == "all" else "a move from your legal moves"
        if self.last_tool_id is not None:
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": self.last_tool_id, "is_error": True,
                 "content": f"Refused: {reason}. Nothing moved. Call do_move again with {which}."}]})
        elif refused.failure in ("max_tokens", "schema_enforcement_failed"):
            pass                                                        # the same request again
        else:
            if not self.messages:
                return Action(None, None, failure="nothing to retry", final=True)
            if self.messages[-1]["role"] != "assistant":               # an empty answer: the same request again
                return self.call(view)
            self.messages.append({"role": "user", "content":
                                  "You didn't call do_move. Answer with exactly one do_move call "
                                  + ("with a free place from the list." if view.get("legal") == "all"
                                     else "from your legal moves.")})
        return self.call(view)


Agent = ClaudeAgent

"""Every paid API call goes through ``Spender.create``: it checks the run's budget and the ledger's cap before the
call, then records the call's ``usage`` and cost in the ledger ``~/edwin-coord/runs/agents/spend.jsonl``.

The API key is read from ``~/edwin-coord/secrets/anthropic.env`` (one line ``ANTHROPIC_API_KEY=...``, made by
Mathias) and passed to the client; it is never printed, logged, exported or copied.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import threading
import time

# USD per million tokens. Source: https://platform.claude.com/docs/en/about-claude/pricing, read live 2026-12-21
# (same figures as the claude-api skill's table cached 2026-11-03): Claude Haiku 5.5 $0.10 input / $0.50 output for
# a prompt of 100K tokens or fewer, $0.50 / $2.50 above (the prompt counts cache reads and writes too); cache reads
# 0.1x the input rate, 5-minute cache writes 1.25x, 1-hour cache writes 2x.
PRICE_SOURCE = "platform.claude.com pricing page, read 2026-12-21 (Haiku 5.5: $0.10/$0.50 per MTok up to a 100K prompt)"
PRICES = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "long_input": 0.50, "long_output": 2.50, "long_above": 100_000},
}
CACHE_READ_X, CACHE_WRITE_X = 0.1, 1.25

KEY_FILE = os.path.expanduser("~/edwin-coord/secrets/anthropic.env")
LEDGER = os.path.expanduser("~/edwin-coord/runs/agents/spend.jsonl")


class BudgetExceeded(Exception):
    """The next call could pass the run's budget or the ledger's cap: no call made."""


class NoKey(Exception):
    pass


def _u(usage, name):
    v = getattr(usage, name, None) if not isinstance(usage, dict) else usage.get(name)
    return int(v or 0)


def cost_usd(model: str, usage) -> float:
    if model not in PRICES:
        raise ValueError(f"no price for {model}: add it to edwin_game/spend.py with its source")
    p = PRICES[model]
    inp, out = _u(usage, "input_tokens"), _u(usage, "output_tokens")
    cr, cw = _u(usage, "cache_read_input_tokens"), _u(usage, "cache_creation_input_tokens")
    long = inp + cr + cw > p["long_above"]
    ri = p["long_input"] if long else p["input"]
    ro = p["long_output"] if long else p["output"]
    return (inp * ri + cr * ri * CACHE_READ_X + cw * ri * CACHE_WRITE_X + out * ro) / 1e6


# The most one picture can cost, in input tokens: ceil(width / 28) * ceil(height / 28) after the API's own resize, at most
# 4,784 on the high-resolution models (Claude 4.7 and later, Haiku 5.5 among them). A 1920 x 1080 picture is 2,691.
# Source: https://platform.claude.com/docs/en/build-with-claude/vision, read live 2026-12-28.
PICTURE_MAX_TOKENS = 4784


def worst_case_usd(params: dict) -> float:
    """An upper bound for one call: every 2 characters of the request a token, a picture at its most, and all of
    max_tokens used."""
    pictures = [b for m in params.get("messages", []) if isinstance(m.get("content"), list)
                for b in m["content"] if isinstance(b, dict) and b.get("type") == "image"]
    n_in = (len(json.dumps(params, default=str)) - sum(len(b["source"].get("data", "")) for b in pictures)) / 2.0
    n_in += PICTURE_MAX_TOKENS * len(pictures)
    return cost_usd(params["model"], {"input_tokens": n_in, "output_tokens": params["max_tokens"]})


def ledger_total(path: str = LEDGER) -> float:
    if not os.path.exists(path):
        return 0.0
    tot = 0.0
    with open(path) as f:
        for line in f:
            if line.strip():
                tot += json.loads(line).get("cost_usd", 0.0)
    return tot


def key_file_exists(path: str = KEY_FILE) -> bool:
    return os.path.isfile(path)


def make_client(key_file: str = KEY_FILE, max_retries: int = 4, timeout: float = 120.0):
    """The Anthropic client, with the key read from the key file (never from the shell, never logged)."""
    import anthropic

    if not os.path.isfile(key_file):
        raise NoKey(f"no API key file at {key_file}: Mathias makes it (S2's sheet, 'The API key')")
    key = None
    with open(key_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise NoKey(f"{key_file} has no ANTHROPIC_API_KEY= line")
    return anthropic.Anthropic(api_key=key, max_retries=max_retries, timeout=timeout)


class Spender:
    def __init__(self, run_id: str, budget_usd: float, ledger_cap_usd: float, ledger: str = LEDGER):
        self.run_id, self.budget, self.cap, self.ledger = run_id, float(budget_usd), float(ledger_cap_usd), ledger
        self.lock = threading.Lock()
        self.ledger_before = ledger_total(ledger)
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = 0
        self.stopped = False
        os.makedirs(os.path.dirname(ledger), exist_ok=True)

    def remaining(self) -> float:
        with self.lock:
            return min(self.budget - self.spent - self.reserved,
                       self.cap - self.ledger_before - self.spent - self.reserved)

    def create(self, client, params: dict, meta: dict):
        """One ``client.messages.create(**params)`` under the budget. Returns (response, ledger record)."""
        est = worst_case_usd(params)
        with self.lock:
            if (self.spent + self.reserved + est > self.budget
                    or self.ledger_before + self.spent + self.reserved + est > self.cap):
                self.stopped = True
                raise BudgetExceeded(f"next call up to ${est:.4f}; run spent ${self.spent:.4f} of ${self.budget:.2f}, "
                                     f"ledger ${self.ledger_before + self.spent:.4f} of cap ${self.cap:.2f}")
            self.reserved += est
        t0 = time.time()
        try:
            resp = client.messages.create(**params)
        except BaseException:
            with self.lock:
                self.reserved -= est
            raise
        latency = time.time() - t0
        cost = cost_usd(params["model"], resp.usage)
        u = resp.usage
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "run": self.run_id, **meta,
               "model": params["model"], "request_id": getattr(resp, "_request_id", None),
               "input_tokens": _u(u, "input_tokens"), "output_tokens": _u(u, "output_tokens"),
               "cache_read_input_tokens": _u(u, "cache_read_input_tokens"),
               "cache_creation_input_tokens": _u(u, "cache_creation_input_tokens"),
               "cost_usd": round(cost, 8), "latency_s": round(latency, 3), "stop_reason": resp.stop_reason,
               "price_source": PRICE_SOURCE}
        with self.lock:
            self.reserved -= est
            self.spent += cost
            self.calls += 1
            with open(self.ledger, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps(rec) + "\n")
                fcntl.flock(f, fcntl.LOCK_UN)
        return resp, rec

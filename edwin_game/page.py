"""One web page with exactly what an LLM receives, for each kind of view, at the same moment of a game.

    python -m edwin_game.page --out what_an_llm_gets.html [--pictures <folder>] [--boards team_build,connect4]

Every message is the request the Claude agent builds for that turn (``ClaudeAgent``, over the dry run's client: nothing is
sent), so the page can't drift from the code. One file, pictures inside, no script. The pictures on the page are smaller
copies (JPEG); what is sent is the PNG at full size, and the page says its size."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os

from edwin_game import players
from edwin_game.agents import make_agent
from edwin_game.dryrun import make_client, tokens_in
from edwin_game.games import make_game
from edwin_game.pictures import FastPictures
from edwin_game.views import build_view

KINDS = {
    "world_text": ("Shared view, as text", "every arm gets this same board, with the same names (today's default)"),
    "own_text": ("Own view, as text", "the board told from this arm's side, in its own words"),
    "world_picture": ("Shared view, as a picture", "the camera straight above the table"),
    "own_picture": ("Own view, as a picture", "the camera on this arm's own hand"),
}
FOUR = {"robot": "gen3_lite", "teams": {"A": [1, 3], "B": [2, 4]}, "turn_order": [1, 2, 3, 4]}
# (title, game, settings, moves on the board, seed): arm 3 is to move, the arm the shared picture shows upside down
BOARDS = {
    "team_build": ("Team build: arms 1 and 3 build one shape together", "team_build",
                   {"robot": "gen3_lite", "teams": {"A": [1, 3]}, "turn_order": [1, 3], "secret": "none"}, 1, 3),
    "tictactoe": ("Tic-tac-toe, 3 x 3", "tictactoe", {**FOUR, "n": 3}, 2, 3),
    "tictactoe4": ("Tic-tac-toe, 4 x 4, two blocked places", "tictactoe", {**FOUR, "n": 4, "blocked": ["B2", "C3"]}, 6, 3),
    "connect4": ("Connect Four", "connect4", {**FOUR, "discs_per_arm": 6}, 10, 3),
    # player 4 is to move: arm 1 looks for it and never moves
    "square_eye": ("Tic-tac-toe, 3 x 3, on the table where one arm only looks", "tictactoe", {**FOUR, "arms": 3, "table": "square_eye", "n": 3}, 3, 3),
}
CSS = """
body{font:15px/1.5 system-ui,sans-serif;color:#1d2330;background:#f5f6f8;margin:0;padding:32px}
main{max-width:1500px;margin:auto} h1{font-size:28px;margin:0 0 8px} h2{margin:48px 0 4px;font-size:22px}
p{max-width:900px} .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:16px}
.card{background:#fff;border:1px solid #d9dde5;border-radius:10px;padding:18px 20px;break-inside:avoid}
.card h3{margin:0;font-size:17px}.sub{color:#5b6475;margin:0 0 12px} .lab{font-size:12px;font-weight:600;color:#5b6475;
text-transform:uppercase;letter-spacing:.05em;margin:14px 0 4px} pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;
font:12.5px/1.45 ui-monospace,Consolas,monospace;background:#f3f5f9;border-radius:6px;padding:10px 12px}
img{width:100%;border-radius:6px;border:1px solid #d9dde5} .world img{width:62%} .warn{background:#fff4e0;border-radius:6px;padding:8px 12px}
@media(max-width:900px){.grid{grid-template-columns:1fr}} @media print{body{background:#fff;padding:0}.card{break-inside:auto}}
"""


def moment(name: str):
    """The game after some of its own random legal moves."""
    from edwin_game.readcheck import position

    _, game, settings, moves, seed = BOARDS[name]
    g = position(game, settings, seed, moves)
    g.tag = f"page/{name}"
    return g


class _Free:
    """The runner's side of an agent, with no money in it."""

    spender = None

    def __init__(self):
        self.client, self.requests = make_client(), []
        self.spender = self

    def create(self, client, params, meta):
        self.requests.append(params)
        return client.messages.create(**params), {"cost_usd": 0.0, "latency_s": 0.0, "request_id": "dry"}


def message(game, arm: int, kind: str, picture: str | None, view: dict) -> dict:
    """The request a Claude agent sends for this turn."""
    ctx = _Free()
    v = build_view(game, arm, {**view, "kind": kind}, picture=picture)
    make_agent({"kind": "claude"}, arm, "page", ctx).act(v)
    return ctx.requests[0]


def small(path: str, width: int = 1100) -> tuple[str, str]:
    from PIL import Image

    with Image.open(path) as im:
        size = f"{im.width} x {im.height} pixels"
        im = im.convert("RGB")
        im.thumbnail((width, width))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode(), size


def card(kind: str, req: dict, picture: str | None, note: str = "") -> str:
    title, sub = KINDS[kind]
    content = req["messages"][0]["content"]
    text = content if isinstance(content, str) else content[-1]["text"]
    tool = req["tools"][0]
    out = [f'<div class="card {kind.split("_")[0]}"><h3>{title}</h3><p class="sub">{sub}</p>']
    if note:
        out.append(f'<p class="warn">{html.escape(note)}</p>')
    out.append(f'<div class="lab">System text</div><pre>{html.escape(req["system"])}</pre>')
    if picture:
        data, size = small(picture)
        out.append(f'<div class="lab">The message: the picture ({size})</div><img alt="{title}" src="data:image/jpeg;base64,{data}">')
    fields = "\n".join(f"  {k}: {v.get('description', '')}" for k, v in tool["input_schema"]["properties"].items())
    out += [f'<div class="lab">The message: the text</div><pre>{html.escape(text)}</pre>',
            f'<div class="lab">How it answers: one call of {tool["name"]}</div><pre>{html.escape(tool["description"])}\n{html.escape(fields)}</pre>',
            f'<p class="sub">About {tokens_in(req):,} tokens in (estimate).</p></div>']
    return "".join(out)


INTRO = """<h1>What one LLM receives</h1>
<p>Four robot arms sit around a table. On its turn, an arm's LLM gets one message and answers with one move. Below, for a few
games, is that whole message in the kinds of view we can give it. In each game it is the same moment, and arm 3 is about to
play (player 4 where one arm only looks). Arm 3 sits at the far side of the picture taken from above, so its own view is that picture turned by half a turn.</p>
<p>In an own view, nothing is named with a word the other arms share: no "C3", no "arm 1".</p>
<p>With today's settings the text views also list the moves played so far, and the picture views don't. In the run that compares
the four views, none of them does: only the way the board is shown changes.</p>"""


def build(boards, pictures: str, view: dict) -> tuple[str, dict]:
    camera, out, facts = FastPictures(pictures), [INTRO], {}
    for name in boards:
        g = moment(name)
        arm = g.to_move()
        who = players.who_does_what(arm, g.settings)
        assert arm == (4 if who else 3), (name, arm)
        out.append(f'<h2>{html.escape(BOARDS[name][0])}</h2><p class="sub">{len(g.history)} move{"s" if len(g.history) > 1 else ""} played, '
                   + (f"player 4 is next: {html.escape(who)}. Its LLM isn't told: it reads the same words as the others." if who else "arm 3 is next.")
                   + '</p><div class="grid">')
        for kind in ("own_picture", "own_text") if who else KINDS:
            pic = camera(g, arm, kind) if kind.endswith("picture") else None
            req = message(g, arm, kind, pic, view)
            note = "From straight above, the rack only shows the top disc of each column: this kind can't be used for this game." \
                if (name, kind) == ("connect4", "world_picture") else ""
            out.append(card(kind, req, pic, note))
            facts[f"{name}/{kind}"] = {"tokens_in": tokens_in(req), "picture": pic}
        out.append("</div>")
    body = "\n".join(out)
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">' \
           f'<title>What one LLM receives</title><style>{CSS}</style><main>{body}</main></html>', facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pictures", default=None, help="where the full-size pictures go (default: beside the page)")
    ap.add_argument("--boards", default=",".join(BOARDS))
    ap.add_argument("--view", default="{}", help="more view settings, as JSON: {\"legal\": \"all\"}")
    a = ap.parse_args(argv)
    page, facts = build(a.boards.split(","), a.pictures or os.path.splitext(a.out)[0] + "_pictures", json.loads(a.view))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()

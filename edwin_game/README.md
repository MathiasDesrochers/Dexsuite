# edwin_game

LLM and scripted agents playing the sim's board games: the layer above `edwin_sim.do_move`. Games run in plain
Python (thousands a second) and any logged game replays on the SO-101 arms unchanged.

Rules, turns, teams, what each agent sees and which model plays are **settings** in a config file: the rules here
are placeholders for a pilot, and Edwin's answers change the settings, not the code.

Run everything from the worktree root with the agents worktree first on the path; on math-desktop:
`~/edwin-coord/py_agents.sh -m <module> ...` (it keeps ROS out and sets `PYTHONPATH` to `~/edwin-coord/wt/agents`),
always through the launcher below.

## On math-desktop: always through the launcher

```
~/edwin-coord/run.sh ~/edwin-coord/py_agents.sh -m pytest edwin_game/tests -q
```

`~/edwin-coord/run.sh` is a copy of `edwin_game/scripts/md_run.sh` (change it there, then copy it). The machine has
30 GB of RAM and no swap, so a job that grows freezes it for hours, and PTL-BlindGrasp's jobs go first. The launcher:
- **refuses** (nothing starts) while a BlindGrasp job runs or its `gpu.lock` is held (exit 70), under 12 GB of memory
  available (71), under 8 GB of disk free (72), or beside another run of ours (73);
- **caps** the job at 6 GB with no swap: over it, the kernel kills our job alone (137);
- **gives way**: every 30 s it looks again and stops our job if a BlindGrasp job has appeared (75);
- stops the job after 30 minutes (124); prints the peak memory; writes the memory curve to
  `~/edwin-coord/logs/mem/<unit>.tsv` (seconds, the job's own MB, the same with the file cache) and one line per run to
  `~/edwin-coord/logs/runs.tsv`.

`EDWIN_MAX_MIN`, `EDWIN_MEM_CAP_MB`, `EDWIN_MIN_MEM_GB`, `EDWIN_MIN_DISK_GB` and `EDWIN_POLL_S` can only make it
stricter. BlindGrasp's always-on demo page (`blindgrasp-page.service`) and idle shells don't count as jobs. To wait for
a free machine: `until ~/edwin-coord/run.sh true 2>/dev/null; do sleep 60; done`.

## What is where

| file | what it does |
|---|---|
| `board.py` | The sim's places, pieces and reach for a scene, without Genesis: `edwin_sim`'s own scene builder runs on a stand-in table. `Board.refuse` answers a move with the sim's refusal text, word for word |
| `games/` | `team_build` (the shape scene), `tictactoe` (3x3 and 4x4), `connect4`. Each: settings over `DEFAULTS`, turns, legal moves (game rules AND the sim's checks), the end, the outcome, the rules text, the board as text and JSON |
| `views.py` | What each agent sees per turn: board, history, its pieces, its legal moves (shuffled with its own seed or not), candidate plans, its secret goal. `hide: teammate_first` is the baseline (the board as if the teammate's first move hadn't happened) |
| `agents/` | One interface, `act(view) -> Action` and `retry(view, refused, reason)`. Scripted: `random`, `list_first`, `planner`, `follower` (`scripted.py`). `claude` (`claude.py`): the Anthropic SDK |
| `spend.py` | Prices (with their source), the API key file, the ledger, the budget |
| `run.py` | The runner: config -> games -> one JSONL log per game, `summary.json`, `summary.md`, the measure |
| `replay.py` | A logged game on the sim arms (`--backend sim`, clip and still) or on the text engine (`--backend text`) |
| `measure.py` | Does the teammate continue the plan the first move committed to; per condition and paired across conditions |
| `simcheck.py` | Text legality = sim legality on random positions (the sim's own `refuse()` on the stand-in table) |
| `sim.py` | `SimMirror`: a game's moves on the sim arms, the table checked against the game, with a clip if asked |
| `clip.py` | Captions on a game's clip |
| `scripts/md_run.sh` | The launcher for math-desktop (above) |
| `configs/` | The configs of S2's checks: scripted (`*_scripted.yaml`) and the paid smoke (`haiku_*.yaml`) |
| `tests/` | `python -m pytest edwin_game/tests -q` |

## Write a config

```yaml
name: team_build_pilot            # the run's name (the run id adds the time)
game: team_build                  # team_build | tictactoe | connect4
settings:                         # merged over the game's DEFAULTS (see games/<game>.py)
  teams: {A: [1, 3]}
  turn_order: [1, 3]
  plan_shape: L4                  # team_build: L4 T4 S4 L5; variants same | mirror; or plans: [[cells], [cells]]
  secret: first_mover             # none | first_mover | team
  random_blocked: 0
view: {order: shuffled, hide: none, history: all}
retries: 1                        # tries after an illegal move before the turn is lost
agents:                           # one per arm in turn_order
  1: {kind: claude, model: claude-haiku-5-5, effort: low, max_tokens: 4000}
  3: {kind: claude, model: claude-haiku-5-5, effort: low, max_tokens: 4000}
conditions:                       # each overrides settings / view / agents / retries
  sees_first: {}
  hidden_first: {view: {hide: teammate_first}}
contrasts:                        # pairs compared seed by seed in the measure
  - [sees_first, hidden_first]
```

Settings per game (all in each game's `DEFAULTS`):
- `team_build`: `teams`, `turn_order`, `plans` (explicit) or `plan_shape` + `plan_variants` + `plans_overlap` +
  `plans_reach_all`, `blocked`, `random_blocked`, `secret`, `moves` (default: the plan's size), `only_plan_cells`,
  `completion_bonus`, `off_plan_cost`, `cubes_per_arm`, `pieces` (own | team), `list_pieces` (next | all).
- `tictactoe`: `n` (3 or 4), `teams`, `turn_order`, `win_length`, `blocked`, `start` (`{"B2": "A"}`: placed before
  turn 0, and on the sim before the game), `pieces_per_arm`, `max_turns`.
- `connect4`: `teams`, `turn_order`, `win_length`, `discs_per_arm`, `start` (`[["c4", "A"], ...]`), `plans`
  (column sets for the measure, if any), `max_turns`.

Claude agent settings: `model`, `effort` (sent explicitly; Haiku 5.5's default would be medium), `max_tokens`
(thinking counts in it), `tool_choice` (`auto`: the model thinks, then calls `do_move`; `forced`: on Haiku 5.5 a
forced call skips thinking), `thinking_display` (`summarized`, logged as the agent's private reasoning).

## Run

```
python -m edwin_game.run --config edwin_game/configs/team_build_scripted.yaml --games 1000 --seed 0 \
    --backend text --out ~/edwin-coord/runs/agents --log lean --concurrency 1
python -m edwin_game.run --config edwin_game/configs/haiku_team_build.yaml --games 5 --seed 0 \
    --budget-usd 1.00 --concurrency 4
```

- Seeds `S..S+N-1` are played in every condition: the same setups, so conditions compare game by game.
- `--backend sim` also plays each accepted move on the sim arms (one game after another; `--record-dir` for clips).
- `--log lean` keeps usage and cost but drops views, prompts and responses (for big scripted runs).
- Paid agents need the key file `~/edwin-coord/secrets/anthropic.env` (one line `ANTHROPIC_API_KEY=...`, made by
  Mathias; the code reads it and never prints, logs or copies it) and `--budget-usd`. Every call goes through
  `spend.Spender`: before a call, its worst case (2 characters a token, all of `max_tokens`) must fit in the run's
  budget and under `--ledger-cap-usd` (default 5.0, S2's cap) on the ledger `~/edwin-coord/runs/agents/spend.jsonl`;
  otherwise no call is made, the game is logged as stopped and no new game starts.

Out: `<out>/<run id>/games/<condition>/<seed>.jsonl` (setup, one line per turn: the view, the exact request, the full
response with summarized thinking, the tool call, usage, cost, latency, the engine's answer, the decision; then the
outcome), `summary.json` and `summary.md` (per condition: outcomes, illegal moves, refusals, errors, tokens and
dollars per call, per move and per game, latency; the measure), `config.json`.

## Replay

```
python -m edwin_game.replay <game log> --backend sim --record out.mp4 --still out.png --out result.json
python -m edwin_game.replay <game log> --backend text
```

One replay at a time. The clip is written frame by frame as the arms move (a move is about 1 GB of raw frames: keeping
them is what froze math-desktop on 21 Dec), and its file is closed even when a move fails, so it plays up to there. A
new recorder must do the same: `imageio.get_writer`, `append_data` per frame, `close()` in a `finally`. Each row of
`--out` gives the move's result, its error in m and the process' memory (`rss_mb`).

## A blind game

`view: {board: blind}`: the agent isn't told where any piece is. No board, no history, no supply count, no turn number;
the places listed are those the arm could use on an empty board (a full column stays listed); the piece is called
`next` and the runner takes the arm's next piece. A place that can't take the piece loses the turn and the agent isn't
told. What is still shown and what happens then are settings under `view.blind` (`views.BLIND_DEFAULTS`):
`show_turn`, `show_moves_left`, `refusal: lose | generic`, and the wording.

```
python -m edwin_game.run --config edwin_game/configs/blind_connect4_haiku.yaml --games 20 --seed 0 \
    --budget-usd 0.50 --concurrency 4
```

`summary.md` then has "Where the pieces went": how often each place was chosen, next to an even spread (what picking
evenly among the listed places gives), and how often a piece landed there. `blind_connect4_scripted.yaml` is the free
version with random agents.

## A live game on the arms, and its clip

```
~/edwin-coord/run.sh <python> -m edwin_game.run --config edwin_game/configs/live_connect4.yaml --games 1 --seed 0 \
    --backend sim --record-dir <clips> --out <runs> --budget-usd 0.30
```

Each accepted move is played on the arms, and the whole table is compared with the game after it. The game and the
table never drift apart: if the piece didn't get there, the arm tries again (`live.arm_retries`), and if the table
still differs the move is not made in the game, the game stops (`status: stopped: arm`) and the log says which move was
asked and where every piece is. A piece knocked off its place stops the game at once. Arms are at home whenever a model
is thinking; a refusal, an answer with no move or a timeout (`timeout_s`, `max_retries` in the agent spec) only loses
the turn. `live.fail_move: {at: <turn>, tries: <n>}` makes a grasp miss on purpose.

`--record-dir` writes `<name>_raw.mp4` (the arms, with `<name>_raw.mp4.marks.json`: which frames are which turn) and
`<name>.mp4`, captioned: per move the arm, its colour, the move and its one private sentence (agent setting
`say_why`), in a panel under the video beside a flat drawing of the board. To redo the captions, or to make a clip of an old game:

```
python -m edwin_game.clip <game log> --raw <name>_raw.mp4 --out <name>.mp4 --sheet <name>.png
python -m edwin_game.replay <game log> --backend sim --record <name>_raw.mp4
```

`live_*.yaml` are the four board scenes with Haiku; `live_scripted.yaml` is the free check on the arms.

## The measure

`python -m edwin_game.measure <run>/games --contrast sees_first,hidden_first`. Per team with candidate plans:
the first mover's first decision commits to the plans it fits; `continues` = the teammate's next decision (first
attempt, legal or not) lies on a committed plan; `chance` = the share of its listed legal moves that do; `excess` =
continues - chance; `list_agree` = the agreement list order alone would give; `finished` = the team completed one
plan. Contrasts are paired by seed with a bootstrap 95 % interval. Compare conditions on `excess`: hiding a move
also changes chance.

## Add an agent kind

One new file `edwin_game/agents/<kind>.py` defining `Agent`, a subclass of `agents.base.BaseAgent` with
`act(view) -> Action` (and `retry` if it should react to a refusal reason). A config then says `kind: <kind>`.
Use `views.render_text(view)` for a text prompt; never pass `view["_meta"]` to a model. A local model through
Ollama or a DSPy program goes the same way; a paid one should go through `ctx.spender` like `claude.py`.

## Add a game

A `Game` subclass in `games/` (see `games/base.py`): `scene`, `DEFAULTS`, `target_kinds`, `prepare`,
`scene_config`, `over`, `outcome`, `rules_text`, `render`, `board_json`, and `plans` if the measure applies; then
register it in `games/__init__.py` and add it to `simcheck.GAMES`.

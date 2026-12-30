# edwin_game

LLM and scripted agents playing the sim's board games: the layer above `edwin_sim.do_move`. Games run in plain
Python (thousands a second) and any logged game replays on the simulated arms unchanged: four Kinova Gen3 lite, or four
SO-101. Where to start, and what else is in this branch: [`EDWIN.md`](../EDWIN.md).

Rules, turns, teams, what each agent sees and which model plays are **settings** in a config file: the rules here
are placeholders for a pilot, and Edwin's answers change the settings, not the code.

Run everything from the repo's root, with it first on the path. On our two machines each worktree has its own Python,
`~/edwin-coord/py_<worktree>.sh -m <module> ...` (it keeps ROS out and sets `PYTHONPATH`): `py_main.sh` for `edwin/main` on
abu. Always through the launcher below.

## On math-desktop and abu: always through the launcher

```
~/edwin-coord/run.sh ~/edwin-coord/py_main.sh -m pytest edwin_game/tests -q
```

`~/edwin-coord/run.sh` is a copy of `edwin_game/scripts/md_run.sh` (change it there, then copy it). math-desktop has
30 GB of RAM and no swap, so a job that grows freezes it for hours, and PTL-BlindGrasp's jobs go first. The launcher:
- **refuses** (nothing starts) while a BlindGrasp job runs or its `gpu.lock` is held (exit 70), under 12 GB of memory
  available (71), under 8 GB of disk free (72), or when all our slots are taken (73: 2 slots on
  math-desktop, 5 on abu);
- **caps** the job at 6 GB with no swap: over it, the kernel kills our job alone (137);
- **gives way**: every 30 s it looks again and stops our job if a BlindGrasp job has appeared (75);
- stops the job after 30 minutes (124); prints the peak memory; writes the memory curve to
  `~/edwin-coord/logs/mem/<unit>.tsv` (seconds, the job's own MB, the same with the file cache) and one line per run to
  `~/edwin-coord/logs/runs.tsv`.

**Beside a training, on abu only** (its file `~/edwin-coord/beside` allows it; math-desktop has too little memory):
`EDWIN_BESIDE=1 ~/edwin-coord/run.sh <command>` runs while a BlindGrasp training is on, and stays small: one of ours at
a time, 4 GB of memory, 20 minutes, two of the processor's cores. It starts only with 24 GB of memory available and 4 GB
of the graphics card free (71, 74), and stops itself when less than 16 GB or 2 GB are left (76). `rm ~/edwin-coord/beside`
stops ours within seconds and keeps it off. Measured on 28 Dec: a `viewcheck` of Connect Four, 88 s, took 2.2 GB of memory
and 0.8 GB of the card.

`EDWIN_MAX_MIN`, `EDWIN_MEM_CAP_MB`, `EDWIN_MIN_MEM_GB`, `EDWIN_MIN_DISK_GB` and `EDWIN_POLL_S` can only make it
stricter. BlindGrasp's always-on demo page (`blindgrasp-page.service`) and idle shells don't count as jobs. To wait for
a free machine: `until ~/edwin-coord/run.sh true 2>/dev/null; do sleep 60; done`.

## What is where

| file | what it does |
|---|---|
| `board.py` | The sim's places, pieces and reach for a scene, without Genesis: `edwin_sim`'s own scene builder runs on a stand-in table. `Board.refuse` answers a move with the sim's refusal text, word for word |
| `games/` | `team_build` (the shape scene), `tictactoe` (3x3 and 4x4), `connect4`. Each: settings over `DEFAULTS`, turns, legal moves (game rules AND the sim's checks), the end, the outcome, the rules text, the board as text and JSON |
| `seats.py` | An arm's own words: `own_name`, `real_place`, `describe`, for every place, piece and board, from where the arm sits |
| `own_text.py` | The rules, the turn's message and the refusals told from an arm's own side; every sentence can be replaced from a config |
| `views.py` | What each agent sees per turn: board, history, its pieces, its legal moves (shuffled with its own seed or not), candidate plans, its secret goal. `hide: teammate_first` is the baseline (the board as if the teammate's first move hadn't happened) |
| `players.py` | Players and arms (`arms: 3`: two players share one), and the players' words |
| `agents/` | One interface, `act(view) -> Action` and `retry(view, refused, reason)`. Scripted: `random`, `list_first`, `first_shape`, `planner`, `follower`, `list_reader` (`scripted.py`), and `seer` (`seer.py`), which decides only from its picture. `claude` (`claude.py`): the Anthropic SDK |
| `spend.py` | Prices (with their source), the API key file, the ledger, the budget |
| `run.py` | The runner: config -> games -> one JSONL log per game, `summary.json`, `summary.md`, the measure |
| `replay.py` | A logged game on the sim arms (`--backend sim`, clip and still) or on the text engine (`--backend text`) |
| `measure.py` | Does the teammate continue the plan the first move committed to; per condition and paired across conditions |
| `chance.py` | Team build's chance level, and what a shared habit gives, on every possible board, for every pair of seats |
| `readcheck.py` | Can the model read its board? A scored question before it plays |
| `simcheck.py` | Text legality = sim legality on random positions (the sim's own `refuse()` on the stand-in table) |
| `sim.py` | `SimMirror`: a game's moves on the sim arms, the table checked against the game, with a clip if asked |
| `clip.py` | Captions on a game's clip |
| `pictures.py` | The picture an LLM gets each turn: live (the arm goes and looks) or fast (pieces put straight, no physics) |
| `picread.py`, `picturecheck.py` | The board read back from a picture's colours; the checks of the pictures on finished runs |
| `dryrun.py` | `--dry-run`: the real client over a stand-in line. Nothing is sent; tokens and price are estimated |
| `page.py` | One page with the whole message (system, text, picture) of the four view kinds on the four boards |
| `scripts/md_run.sh` | The launcher for math-desktop and abu (above) |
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
- All: `robot`, `arm_camera`, and `arms: 3` (below).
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

## Each arm's own view

`view: {kind: own_text}` tells the game to each arm from its own side of the table; `world_text`, the default, is the one
board with one set of names for everyone. With one shared view, two copies of a model can agree by habit alone ("the
first one listed"). With own views that habit takes them to different places, and only reading the teammate's move brings
them together.

- **Places:** 'row 2, column 4', rows counted from the nearest to the arm, columns from its left. Connect Four: columns
  from its left. **Arms:** 'the arm across from you', 'on your left', 'on your right'. **Pieces:** 'cube 3' is its own
  third. No name is shared: not in the rules, the tool, a refusal or the order of a list (`canonical` is the arm's own
  reading order). The answer comes back in the same words; the code finds the real place, and the logs keep real names,
  with the arm's words beside them. Words that fit no place are refused, with the usual retry.
- **Settings:** `own_words: {<key>: <words>}` replaces any name (`seats.WORDS`) or sentence (`own_text.TEXT`).
  `each_side: ""` stops telling an arm that the others see the table from their own side. `arm_numbers: true` gives the
  arms their shared numbers back. `plan_order: game` lists the same shape first for everyone, in any kind.
  `hide`, `order` and `board: blind` work as before.
- **Connect Four:** the rack stands on the diagonal. Arms 1 and 3 match by a half turn, 2 and 4 too; 1 and 2 are mirror
  images. Arms 1 and 4 are on the same face of the rack, so they count the columns alike, and so do 2 and 3.
- **Pictures:** `own_picture` and `world_picture` send a picture instead of the drawn board, and no list of past moves
  unless `history: all`. The path comes from `view.picture` (it may hold `{arm} {turn} {seed} {game}`) or from the
  runner itself (next section).
- **`view.legal`:** `free` (default) lists only the places the arm can use now, so the list tells which are taken without
  looking: all of them in team build and tic-tac-toe, only full columns in Connect Four. `all` lists every place the arm
  could ever use; a taken one is refused with "X is taken", without saying by whom.
- **The robot:** `settings: {robot: gen3_lite}` changes "SO-101" to "Kinova Gen3 lite" in every prompt.

```
python -m edwin_game.run --config edwin_game/configs/own_view_scripted.yaml --games 1000 --log lean --concurrency 1
python -m edwin_game.chance [--all-reach]
```

## Pictures: each LLM sees through its own arm's camera

A condition with `kind: own_picture` or `world_picture` needs nothing else: the runner takes the picture before each turn.

```
# live: the arm goes to its look pose, takes its picture, comes home; its agent answers; it moves
python -m edwin_game.run --config edwin_game/configs/play_team_build_seer.yaml --conditions own --games 1 --backend sim
# fast: the table is built once, the pieces are put where the game says, no physics
python -m edwin_game.run --config edwin_game/configs/play_team_build_seer.yaml --games 50 --backend text
```

- Both need Genesis. The pictures go in `<run>/pictures/<condition>/<seed>/turn_NN.png`, never overwritten; the turn's log
  line has the path, the fingerprint and the board it was taken of. In the live way the table is compared with the game
  before and after the look, and after every move: a difference stops the game (`stopped: picture`, `stopped: arm`) and says
  where. `live: {watch_touches: true}` also counts touches.
- `world_picture` can't be used for Connect Four: from straight above only the top disc of each column shows.
- `--games 0` runs the reading check alone (`gen3_read_*_haiku.yaml`: PAID).
- `--dry-run` runs any config with a Claude agent up to the call, for free: it needs no key and prints the number of calls and
  the estimated price.

```
python -m edwin_game.picturecheck read <run> ...               # is every picture the right one?
python -m edwin_game.picturecheck same <live run> ... --work <folder>      # live against fast
python -m edwin_game.picturecheck leaks <run> ...              # a shared name in an own view?
python -m edwin_game.page --out page.html
```

## Three arms, four players

`settings: {robot: gen3_lite, arms: 3}`: four LLMs on three arms. A **player** is one LLM, an **arm** the motors. Players 1
and 3 (team A, across from each other) have an arm each; players 2 and 4 (team B) share arm 2, which turns right to look
for one and left for the other. They stay two agents, with their own memory, pieces and picture. The numbers (looks,
waiting places) are in `edwin_sim/three_arms.json`. Without the setting nothing changes, not a letter.

- **In the code and the logs** `arm`, `owner`, `agents`, `teams` and `turn_order` mean the player. A turn also has `robot_arm`
  (the arm that moved) and `look` (right, left or none); the setup has `robot_arms`.
- **The words:** `view.calls_them: arm | player`. `player` is the only choice with `arms: 3`, and works with four arms too, so
  that the two tables can be played with the same words. A prompt then says "You are one of four players around a table";
  the others are 'your teammate' and 'an opponent', never a side of the table. No prompt says that two players share an arm.
- **Own view:** players 2 and 4 are told the table from the side their picture is taken from: 2 as player 1 is, 4 as player 3.
- **What words can't hide:** the shared picture from straight above shows three arms.
- `configs/three_<board>_scripted.yaml` (text), `three_<board>_seer.yaml` (pictures, free), `three_tictactoe_haiku.yaml` (PAID).

## A fair test

- **Seats swapped:** `swap_seats: true` at the top of a config plays each condition a second time on the same boards with
  each team's agents in each other's seats (`<name>_swapped`). `measure.both_ways` gives the mean of the two and the seat
  effect. One agent in both seats is played once.
- **No natural middle:** `seats.same_name(scene, arms, config)` lists the places those arms call the same.

  | board | the middle | take it away with |
  |---|---|---|
  | team build 5x5 | C3 | `blocked: [C3]` |
  | tic-tac-toe 3x3 | B2 | `blocked: [B2]` |
  | tic-tac-toe 4x4 | none | |
  | Connect Four | c4 | `start: [[c4, A], [c4, B], [c4, A], [c4, B], [c4, A], [c4, B]]`; not in the blind view, which lists full columns |

  "The one nearest the middle" stays a habit two facing arms can share, even with the middle place gone. In team build only
  shapes that are each other's half turn (given by hand in `plans`) leave it nothing to hold on to.
- **Can it read its board?** `read_check: {boards: 10}` asks each model, before any game, which pieces are where from
  each seat it plays, and scores the answers (`read_check.jsonl`, `summary.md`).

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

## The tests

`python -m pytest edwin_game/tests -q`. `EDWIN_FULL_CHECKS=1` also runs every game of the two long ones: today's prompts
unchanged byte for byte (`golden_prompts.json`, made before `view.kind` existed), and no shared name in 200 own-view
games a board.

## The measure

`python -m edwin_game.measure <run>/games --contrast sees_first,hidden_first`. Per team with candidate plans:
the first mover's first decision commits to the plans it fits; `continues` = the teammate's next decision (first
attempt, legal or not) lies on a committed plan; `chance` = the share of its listed legal moves that do; `excess` =
continues - chance; `list_agree` = the agreement list order alone would give; `finished` = the team completed one
plan. Contrasts are paired by seed with a bootstrap 95 % interval. Compare conditions on `excess`: hiding a move
also changes chance. With `view.legal: all` a first try onto a taken place counts as a reading error (`tried_taken`), not
as a continuation, and chance is over the whole list.

## Add an agent kind

One new file `edwin_game/agents/<kind>.py` defining `Agent`, a subclass of `agents.base.BaseAgent` with
`act(view) -> Action` (and `retry` if it should react to a refusal reason). A config then says `kind: <kind>`.
Use `views.render_text(view)` for a text prompt; never pass `view["_meta"]` to a model. A local model through
Ollama or a DSPy program goes the same way; a paid one should go through `ctx.spender` like `claude.py`.

## Add a game

A `Game` subclass in `games/` (see `games/base.py`): `scene`, `DEFAULTS`, `target_kinds`, `prepare`,
`scene_config`, `over`, `outcome`, `rules_text`, `render`, `board_json`, and `plans` if the measure applies; then
register it in `games/__init__.py` and add it to `simcheck.GAMES`.

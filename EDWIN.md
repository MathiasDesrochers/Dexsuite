# Edwin: LLM agents playing board games on four robot arms

What the branch `edwin/main` adds to DexSuite. Four arms stand around one table. Each arm has its own LLM: it looks through
the camera on its own arm, gets the rules and the board from its own side of the table, and asks for one move at a time,
`do_move(arm, piece, place)`. A script does the motion. The agents never send each other a message.

| folder | what it is |
|---|---|
| [`edwin_game/`](edwin_game/README.md) | the games, what each LLM sees, the LLM calls, the runner, the measures. Also runs without a simulator |
| `edwin_sim/` | the arms, the table, the scenes and the scripted moves in Genesis, and each arm's own camera |
| [`edwin_real/`](edwin_real/README.md) | the same `do_move` on real arms: Kinova Gen3 lite, and [SO-101](edwin_real/so101/README.md). Three real Gen3 lite have made whole moves in the air with it (30 Dec 2026), their cameras on since 31 Dec; no real cube yet. Games and the SO-101 on stand-in arms only |

Everything else is DexSuite's.

## What works, in simulation

| | 4 Kinova Gen3 lite | 4 SO-101 |
|---|---|---|
| shape game (`team_build`), tic-tac-toe 3x3 and 4x4, Connect Four | yes | yes |
| each LLM decides from its own arm's picture | yes | not yet: the camera is on the arm, its pictures aren't used |
| Jenga, moves asked for by a script | 18 layers, plain and leaning | 6 layers, only with the camera off (`arm_camera: false`): its bracket blocks the push |
| Jenga played by LLMs | not yet: `edwin_game` has no Jenga | not yet |

No LLM has played on the Gen3 lite yet: every call was tried with a stand-in, nothing sent.

**Three arms for four players** (`arms: 3` in a game's settings, Gen3 lite only): players 2 and 4 share one arm, which turns to
one side for one player's picture and to the other for the other's. Players 1 and 3, across from each other, are the team to
test. Whole games of 3x3, 4x4 and the shape game play in the simulator, 3x3 and 4x4 on stand-ins of the real arms. In Connect
Four one of the two players sees the rack almost from its edge: use four arms there. The configs are the `three_...` ones, the
places and looks are in `edwin_sim/three_arms.json`.

**The table as it was built** (`table: square`): four Gen3 lite at the corners of a square of 64 cm, the board turned 45 degrees in the
middle, hands that lean outward to reach. `table: square_eye`: the same, and the arm that can't move only looks: its camera gives one
player its picture, another arm moves that player's cubes. Whole 3x3 and 4x4 games play so in the simulator and on stand-ins of the real
arms (`square_...yaml`, `square_eye_...yaml`).

## Try it

From the root of the repo. A `gen3_...` config is for the Gen3 lite.

```bash
# 1. games in text: no simulator, no key, a second or two
python -m edwin_game.run --config edwin_game/configs/gen3_team_build_scripted.yaml --games 10

#    the same with three arms for the four players
python -m edwin_game.run --config edwin_game/configs/three_tictactoe_scripted.yaml --games 5

# 2. the LLM calls with a stand-in: nothing is sent, and it says what the run would cost
python -m edwin_game.run --config edwin_game/configs/gen3_four_views_haiku.yaml --games 1 --dry-run --conditions world_text,own_text
```

The rest needs the simulator (Genesis 0.4.3, see DexSuite's README) and a machine that can draw:

```bash
# 3. a whole game on the simulated arms: each one goes and looks, then moves. A small program that only reads
#    the picture's colours decides. Also play_tictactoe_seer, play_tictactoe4_seer, play_connect4_seer
python -m edwin_game.run --config edwin_game/configs/play_team_build_seer.yaml --conditions own --games 1 --backend sim

# 4. a film of a finished game, with what the deciding arm sees in the corner. Command 3 ends with the run's folder
#    ("out"); the game's log is in it
python -m edwin_game.clip <out>/games/own/000000.jsonl --film --out film.mp4

# 5. one page with everything an LLM gets, for the four games and the four kinds of view
python -m edwin_game.page --out what_an_llm_gets.html
```

## The benchmark: ready, not started

It needs an API key (`edwin_game/spend.py` says where it's read from) and a budget: without `--budget-usd` nothing is sent.
Try each command with `--dry-run` instead first.

1. **Can the model read its board?** No game is played.
   `python -m edwin_game.run --config edwin_game/configs/gen3_read_team_build_haiku.yaml --games 0 --budget-usd 0.50`
   (also `gen3_read_tictactoe_haiku`, `gen3_read_tictactoe4_haiku`, `gen3_read_connect4_haiku`)
2. **The same boards in four kinds of view:** shared or own side, in text or as a picture.
   `python -m edwin_game.run --config edwin_game/configs/gen3_four_views_haiku.yaml --games 25 --conditions world_text,own_text,world_picture,own_picture --budget-usd 1`
3. **Did an arm follow its teammate's shape?** `python -m edwin_game.measure <run>/games --contrast world_picture,own_picture`

The rules, the turns, the teams, what each agent sees and which model plays are settings in the config, not code
([how to write one](edwin_game/README.md#write-a-config)). In Connect Four, don't use the picture from above: each column only
shows its top disc.

## Tags
`gen3-boards-v2`: the table, the four board games and the real camera collar. `gen3-jenga-v3`: Jenga. The older `gen3-...`
tags have a stand-in camera or a planner that doesn't see the piece in the hand.

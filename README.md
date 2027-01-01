# Four arms, two games, no words

Four robot arms (Kinova Gen3 lite) stand around one table. An LLM decides for each arm. They play on the same team, and they can't say anything to each other: each one only sees the table, from its own arm's camera.

- **Connect 5:** in turns, each puts a cube on the 5 x 5 board. A full line of five cubes of any colours, a row, a column or a long diagonal, and all four win. A taken cell costs the turn.
- **Meeting point:** all at once, each puts its cube on one of four plates. All four cubes on the same plate, and all four win. Otherwise another round.

Any LLM plugs in, and every game ends in a table of numbers. It needs no graphics card. Tried on Windows and Linux, not yet on a Mac.

## Start

Python 3.10 or newer. In this folder, in a fresh environment:

```
pip install .
python -m fourarms play connect5 --table pictures --view nearest --games 5 --out runs/first
python -m fourarms results runs/first
python -m fourarms show runs/first
```

That's five games by a small program (no LLM), its numbers, and a page with exactly what each arm's player got and answered, turn by turn (`--open` opens it). `python -m fourarms play meeting` is the other game.

## With your LLMs

```
python -m fourarms models --new
```

writes `models.ini`, with examples: a server of your own (vLLM, llama.cpp, Ollama, LM Studio), OpenAI, Anthropic. A model is a few lines: where it is, its name, its price, and the NAME of the environment variable that holds its key. Never put a key in the file. Then:

```
python -m fourarms models --ask local
python -m fourarms play connect5 --table pictures --view nearest --team local --games 20 --dry-run
python -m fourarms play connect5 --table pictures --view nearest --team local --games 20 --out runs/local
```

The first makes one short call, to see that it works. The second calls nobody: it says how many calls such a run makes and what it can cost, and its games count for nothing. A model with a price needs `--budget <dollars>`: the run stops before a call that could pass it.

Four different ones: `--team local,haiku,local,haiku`. They move one seat on with every game (`--rotate no` keeps them).

**Nothing to plug in yet?** `python -m fourarms stand-in`, in another terminal, is a server that answers like an LLM's. The model `standin` of `models.ini` uses it.

## The settings

`python -m fourarms play connect5 --help` lists them all. The ones that make an experiment:

| | |
|---|---|
| `--table` | `text`: no picture, thousands of games. `pictures`: each gets its arm's picture. `arms`: the arms really move, in physics |
| `--view` | Connect 5: `whole`, `nearest` (its two nearest rows), `random` (12 cells), `blind`. Meeting point: `whole`, `blind` |
| `--see` | `picture`, or `words`: the same view, written |
| `--names` | `hidden`, or `told`: each LLM knows which model sits where |
| `--cells` | `own`: rows and columns count from its own side. `shared`: A1 to E5 for everybody |
| `--plates` | `signs`: a circle, a triangle, a star and a heart, the same for all. `sides`: "near left" from its own side |
| `--arm1` | `plays`, or `helped`: arm 1 stands still and its neighbours move its cubes. The LLMs aren't told |
| `--seed` | the same seed gives the same games |

What an LLM is told is in `fourarms/prompts/`, one file a game. `--prompts my_folder` uses yours.

## The numbers

| | |
|---|---|
| Success | games won, of those that ended |
| Attempts | Connect 5: tries a game, everybody's, the lost ones too. It stops at 25 |
| Rejects | Connect 5: tries a game on a cell that had a cube already |
| Optimal | Connect 5: games won with the first five tries |
| Rounds, At once | Meeting point: rounds a game; games won in the first. By pure luck that's 1 in 64 |
| Group | Meeting point: the most cubes on one plate after the last round |
| No answer | turns a game lost because no answer could be read, even when asked once more |

A game that was stopped (a server down, a cube that fell) is listed apart, in no number. `results runs/a runs/b --csv all.csv` takes many runs, and writes one line a game.

Everything is in `runs/<name>/games/`, one file a game: each text, each picture, each answer, the tokens, the time and the cost. `python -m fourarms replay runs/first` plays them again from those files and checks that they end the same.

## For people who watch

```
python -m fourarms screen runs/first
python -m fourarms film runs/first
```

The first is a page to put beside the table: the board, what each arm sees, the tries, "messages between them: 0", and the models' names hidden until you ask. It follows a game while it's played. The second films a game with arms that move. With `ffmpeg` installed it's an mp4.

## Your own player, your own table

A player is a class with one function, `choose(turn)`; `fourarms/players.py` has four to copy, and says what it gets. `--team my_file:Mine` uses it. A table is the same: `--table my_file:Mine`, with the functions of `Table` in `fourarms/tables.py`. That's how the real arms plug in (`edwin_real/`).

## Good to know

- **The arms hold a cube by a trick:** it's fixed to the closed fingers until they open. The fall into the pocket, and the push on its top, are physics. So this says nothing about gripping.
- **Moving arms take time:** about 5 seconds of computer for a move, a few minutes for a film. The LLMs' choices don't depend on it: use `pictures` for the numbers, `arms` for the films.
- **A model that refuses** counts as no answer. No other model is ever asked in its place.
- **Never tried:** a model with a price, a Mac, hundreds of games with pictures on a server with many models. The server calls were tried on the stand-in, and with one small model on llama.cpp.
- The arm's model comes from Kinova and DexSuite: their licences are in `fourarms/arm/`.
- The tests: `pip install pytest`, then `python -m pytest fourarms`.

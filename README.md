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

## Plug in your LLMs

There are two ways in, and it's the same game: the same words and pictures, the same rules, the same numbers. Each of the four seats can have its own.

| | when |
|---|---|
| **1. This program calls your server** | Your LLM answers at an address that this computer can reach: vLLM, llama.cpp, Ollama, LM Studio, OpenAI, Anthropic. Nothing to write |
| **2. Your program asks for its turns** | Your LLM runs inside your own program, or where this computer can't reach it. Or you have your own prompts, memory or tools around it. One file to fill in, nothing to install. The same file plays at your own table, at somebody else's, and at the real arms |

### 1. This program calls your server

1. `python -m fourarms models --new` writes `models.ini`, with examples. A model is a few lines: where it is, its name, its price, and the NAME of the environment variable that holds its key. Never put a key in the file.
2. `python -m fourarms models --ask local` makes one short call, to see that it works.
3. It plays:

```
python -m fourarms play connect5 --table pictures --view nearest --team local --games 20 --out runs/local
```

With `--dry-run` it calls nobody: it says how many calls such a run makes and what it can cost, and its games count for nothing. A model with a price needs `--budget <dollars>`: the run stops before a call that could pass it. Four different ones: `--team local,haiku,local,haiku`. They move one seat on with every game (`--rotate no` keeps them).

**Nothing to plug in yet?** `python -m fourarms stand-in`, in another terminal, is a server that answers like an LLM's. The model `standin` of `models.ini` uses it.

### 2. Your program asks for its turns

Somebody opens a table for a player from outside. At home that's you, in another terminal:

```
python -m fourarms play connect5 --table pictures --view nearest --team outside --games 20 --out runs/mine
```

Your side is one file, `plug_in.py`, with Python 3.8 or newer. Copy it anywhere, it needs nothing else of this folder:

1. **Fill in `think(turn)`,** at its top. It gets the words and the picture of one turn, and gives back your LLM's whole text. As it is, it answers at random. `ask_a_server(turn)`, just below, asks any server that speaks like OpenAI's.
2. `python plug_in.py --check` says if the table is there, if your ticket is good, and if `think`'s answer can be used.
3. `python plug_in.py` plays, until the table closes. Stopped in the middle and started again, it goes on where it was.

**Your ticket.** The table makes one at random for each player. On the table's own computer, `plug_in.py` finds it by itself. Anywhere else, whoever runs the table gives it to you, and the file asks you for it.

**Seats.** It takes every free one. `SEATS = [2, 3]` leaves the others: to another copy with another LLM, or to names in the team, like `--team outside,local,outside,local` (arms 2, 4, 3 and 1, in the order they play).

### What your LLM gets, and what it may answer

At each turn it gets three things, and nothing else: the rules (`turn["system"]`, the same at every turn), the turn (`turn["text"]`, with what came of its own turns before), and what it sees (`turn["picture"]`, a PNG of 648 by 580). With `SEE = "words"` there's no picture: the same view is written in the text.

It may write as much as it wants. The last `{...}` in its text is its answer. Two real turns, as they were sent:

**Connect 5,** arm 3's third turn. With `--view nearest` each sees its two nearest rows:

<img src="docs/turn-connect5.png" width="420" alt="The board from arm 3's side: three cubes in its two nearest rows, dark boxes over the rest">

```
Your turns so far:
1. row 4, column 4. It was taken. The turn was lost.
2. row 2, column 2. It was free, and a cube was put there.

The picture shows the board now.

It's your turn. Which cell?
```

It answered `{"row": 1, "column": 5}`: a row and a column from 1 to 5, counted from its own side.

<details><summary>The rules it got with it, word for word</summary>

```
You choose the moves of one robot arm. Four arms stand around a table, one on each side, and each has its own player. The four of you are one team.

The board has 5 rows and 5 columns. Your team wins as soon as one line of five cells is full: a row, a column, or one of the two long diagonals. It doesn't matter who filled the cells, and the colour of the cubes doesn't matter either. Win in as few turns as you can. The game stops after 25 turns, everybody's counted together.

You take turns, always in the same order. On your turn you name one cell.
- If it's free, a cube is put there.
- If it's taken, nothing moves and the turn is lost. Only you are told.

Nobody can send a message to anybody.

Cells are named from your own side of the table: row 1 is the row nearest to you, and column 1 is on your left. The others name them from their own sides.

On each of your turns you get a new picture from your own arm's camera. What is near you is at the bottom. You only see the ten cells nearest to you. Each of the other cells is under a dark box: a cube may or may not be there. The long dark boxes around the board cover cubes that aren't on it yet. The small numbers beside the board count the rows and the columns.

Think as long as you need, then end with one line of JSON:
{"row": <1 to 5>, "column": <1 to 5>}
```

</details>

**Meeting point,** arm 2's second turn:

<img src="docs/turn-meeting.png" width="420" alt="The board from arm 2's side: four plates, each with a paper sign, and the four cubes on three of them">

```
You haven't met yet. Your choices so far:
1. heart.

The picture shows the table now.

The plates, in no special order: star, triangle, heart, circle.
Which plate?
```

It answered `{"plate": "triangle"}`: one of the four names.

<details><summary>The rules it got with it, word for word</summary>

```
You choose the moves of one robot arm. Four arms stand around a table, one on each side, and each has its own player. The four of you are one team.

There are four plates on the table, one in each corner of the board. All four players choose a plate at the same time, and nobody sees what the others choose. Then each arm puts its cube on the plate its player chose. Your team wins as soon as all four cubes are on the same plate. If they aren't, everybody chooses again, and the cubes move to their new plates. You may choose the same plate again. Win in as few rounds as you can. The game stops after 6 rounds.

Nobody can send a message to anybody.

Each plate has its own paper sign beside it. The signs are the same for everybody.

In each round you get a new picture from your own arm's camera. What is near you is at the bottom. A plate is a square of four pockets. The long dark boxes around the board cover cubes that aren't on a plate yet.

Think as long as you need, then end with one line of JSON:
{"plate": "<the name of a plate>"}
```

</details>

**With `SEE = "words"`,** what arm 3 sees above is in the text instead:

```
The board now (O an orange cube, B a blue cube, . free, ? you can't see it):
row 5   ?  ?  ?  ?  ?
row 4   ?  ?  ?  ?  ?
row 3   ?  ?  ?  ?  ?
row 2   .  O  .  .  O
row 1   .  .  B  .  .   nearest to you
column  1  2  3  4  5
```

**An answer that can't be used** (no `{...}` in it, a row 7): it's told why, and asked once more. If that one can't be used either, the turn is lost in Connect 5, and in Meeting point its cube stays where it is.

<details><summary>The four messages, to write a sender of your own</summary>

JSON over plain HTTP. You always start, so nothing has to be opened on your side. All but the first need the header `Authorization: Bearer <your ticket>`.

**Who's there?** `GET /`

```
{"fourarms": "1.0", "messages": 1, "game": "connect5", "answer": {"row": [1, 2, 3, 4, 5], "column": [1, 2, 3, 4, 5]}, "ticket": true}
```

`messages` is the version of these four. `game` is null when none is open. `ticket` says if yours is good.

**I take these seats.** `POST /join` with `{"name": "my LLM", "seats": "any", "see": "picture"}`. `seats` can be a list, like `[2, 3]`, and `see` can be `"words"`.

```
{"seats": [2, 4, 3, 1], "see": "picture"}
```

**My next turn?** `POST /next` with `{"seat": 3}`. It stays open until there is one, 25 seconds at most. Meeting point asks all four seats at once: ask for each on a connection of its own.

```
{"turn": "1-3-3", "game": "connect5", "seat": 3, "number": 3, "system": "You choose the moves of one robot arm...", "text": "Your turns so far:...",
 "picture": "iVBORw0KGgo... (a PNG, base64)", "answer": {"row": [1, 2, 3, 4, 5], "column": [1, 2, 3, 4, 5]}, "before": []}
```

Nothing yet: `{"turn": null, "why": "nothing yet"}`. Ask again. The games are over: `{"turn": null, "over": [{"status": "finished", "won": true, "tries": 9}], "closed": false}`, once for each seat. `closed` is true when the table closes.

**My answer.** `POST /answer` with `{"turn": "1-3-3", "text": "<all that your LLM said>", "log": {"model": "...", "tokens_in": 812}}`.

```
{"taken": true}
{"taken": false, "why": "there is no line of JSON with \"row\" and \"column\"", "again": true}
```

`again`: the same turn comes once more, and its `before` has what was said and what the LLM is told now. False: this turn is over, go on with `/next`.

The codes: 200, and with a `why`: 400 (not a message), 401 (the ticket), 403 (not your seat), 409 (the seat or the turn is taken), 413 (over 4 MB).

</details>

### From another computer

By default the table listens on its own computer only. An ssh tunnel takes it to another one, encrypted, with nothing open to the world. Leave it running in a terminal of its own.

- **The table's computer can log in to yours.** On the table's side:

```
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -R 8070:127.0.0.1:8070 name@your-computer
```

- **Or yours can log in to the table's.** On your side:

```
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 8070:127.0.0.1:8070 name@the-tables-computer
```

Either way, your computer now has the table at `http://127.0.0.1:8070`, where `plug_in.py` looks for it. If the network is gone for a minute, `ssh` ends: start the same line again. The game waited, and goes on. Everybody who uses that computer can knock there: that's what the ticket is for. If port 8070 is taken on your computer, put another one in the place of the first 8070, and the same in `TABLE`.

- **On a private network that you trust, or Tailscale:** the table listens at its own address there, with `--listen <its address>`, and you use `--table http://<its address>:8070`. The network carries it as it is, not encrypted (Tailscale encrypts by itself). An address that the whole internet can reach is refused.

### What never happens

- **Only a place on the board comes in.** No joint, no arm, no cube, no setting. At the real arms, a cube moves once the person at the table lets it.
- **Only what an LLM gets goes out.** Never another seat's view, another seat's lost turn, the camera's own picture, or the log of a running game.
- **No turn is lost because of the line.** If your program stops or the line is cut, the game waits, 15 minutes for one turn (`--wait` times `--patience`). After that it's stopped, and it counts for nothing: it's no loss.
- **Nothing moves twice.** An answer that comes late, a second one, or one for a seat that isn't yours, is refused.
- **Your ticket and your keys are in no log.** What your LLM said is, and what you send about it beside its text (the model, the tokens). What happened inside your program, the log says it doesn't know.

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

## The control panel

For whoever runs the table, with players from outside or without:

```
python -m fourarms panel --open
```

It's a page for this computer alone. Which table, which game, who decides for each arm; then start, pause, one move at a time, stop, reset. It shows the board, what each arm sees, all that each LLM got and said, and who has come in from outside. It makes the tickets.

At the real arms there's a door between the game and the arms. It's closed at the start, and again after each run: nothing moves until somebody opens it on the page, and then each move waits for its own yes. STOP, or the Esc key, stops an arm in the middle of a move, its fingers too; while no game is on, it's `./edwin stop`: every arm that answers, whoever moves it. While the page is closed, no new move begins. `--go` is what makes "the real table" the real arms, and `--speed 1` makes them slow (up to 4). Without `--go` the same code drives pretend arms.

## Your own player, your own table

A player inside this package is a class with one function, `choose(turn)`; `fourarms/players.py` has four to copy, and says what it gets. `--team my_file:Mine` uses it. A table is the same: `--table my_file:Mine`, with the functions of `Table` in `fourarms/tables.py`. Real arms plug in the same way.

## Good to know

- **The arms hold a cube by a trick:** it's fixed to the closed fingers until they open. The fall into the pocket, and the push on its top, are physics. So this says nothing about gripping.
- **Moving arms take time and memory:** about 5 seconds of computer for a move, a few minutes for a film, and 2 to 3 GB while the table is open. The LLMs' choices don't depend on it: use `pictures` for the numbers, `arms` for the films.
- **A model that refuses** counts as no answer. No other model is ever asked in its place.
- **Never tried:** a model with a price, a Mac, hundreds of games with pictures on a server with many models. The server calls were tried on the stand-in, and with one small model on llama.cpp.
- **Nor, with a player from outside:** a real LLM behind `plug_in.py`, and real arms. Its random player was, from another computer through both kinds of tunnel, and its `ask_a_server` with the stand-in. The door and STOP were tried on pretend arms that answer like the real ones.
- The arm's model comes from Kinova and DexSuite: their licences are in `fourarms/arm/`.
- The tests: `pip install pytest`, then `python -m pytest fourarms`.

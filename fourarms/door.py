"""Between a game and what it moves. The runner comes by here before each move (``play.run(..., door=Door())``), and the move is made once somebody
lets it. At arms like the real ones it stands between the table's code and each arm too: whatever moves an arm asks here first.

    closed           arms like the real ones: nothing moves until somebody opens it. Closed at the start, and again after each run
    one at a time    each move waits for its own yes: what the player said, which arm, from where to where
    paused           what has begun ends, nothing new begins
    nobody watches   arms like the real ones: no new move begins while no page of the panel is open
    stop             at once, for good: each arm is told over a connection of its own, as ``./edwin --seat N stop`` does from another terminal
"""

from __future__ import annotations

import contextlib
import threading
import time

from fourarms.board import HOME, helper
from fourarms.tables import TableStopped, pick

HARMLESS = {"read", "prepare", "stop", "quick_stop", "named_pose", "log", "say"}        # what an arm can be asked without moving. All the rest asks the door


class Held:
    """An arm as the table's code has it. What moves it goes by the door, and so does any function that isn't known to be harmless."""

    def __init__(self, arm, number: int, door: "Door"):
        object.__setattr__(self, "_held", (arm, number, door))

    def __getattr__(self, name):
        arm, number, door = object.__getattribute__(self, "_held")
        what = getattr(arm, name)
        if name in HARMLESS or not callable(what):
            return what

        def asks(*a, **k):
            door.may(number)
            return what(*a, **k)
        return asks

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_held")[0], name, value)


class Door:
    """One for each run. ``watched``: does anybody look at the page right now?"""

    def __init__(self, one: bool = False, watched=lambda: True, say=print):
        self.cond = threading.Condition()
        self.one, self.watched, self.say = one, watched, say
        self.table, self.arms, self.stops = None, {}, {}         # arms: {number: the arm itself}; stops: {number: the connection that stops it}
        self.open, self.paused, self.stopped = True, False, ""
        self.wants: dict | None = None                           # the move that waits for somebody
        self.moving: dict | None = None                          # the one that's being made
        self.turns: dict[int, dict] = {}                         # {seat: what its player got this turn, and what it said}
        self.n = self.yes = 0

    # -------------------------------------------------------------- the table behind it
    def at(self, table) -> None:
        """This table is behind it now. Arms like the real ones: it closes, each is held, and the way to stop it is open before anything moves."""
        self.table = table
        if not (links := getattr(table, "links", None)):
            return
        from edwin_real.driver import ArmError

        self.open, self.one = False, True
        for k, x in list(links.items()):
            try:
                self.stops[k] = self._way_to_stop(x)
            except ArmError as e:
                raise SystemExit(f"not started: the way to stop arm {k} doesn't open: {e}") from None
            self.arms[k], links[k] = x, Held(x, k, self)

    def _way_to_stop(self, x):
        """A second connection to this arm, as another terminal would have it. It can stop it, and nothing else: no ``go``."""
        from edwin_real.driver import Arm

        return Arm(x.ip, x._login, x.guards, go=False, port=x.port, say=lambda *_: None, plug=x.plug, expect=x.expect).__enter__()

    def leave(self) -> None:
        """The run is over: closed, and the ways to stop with it. The table's arms are its own again, and held no more by this door."""
        self.shut()
        for k, x in self.arms.items():
            self.table.links[k] = x
        for s in self.stops.values():
            s.close()
        self.arms, self.stops, self.table = {}, {}, None

    # -------------------------------------------------------------- what somebody does
    def let(self, **what) -> None:
        """``open``, ``one``, ``paused``: True or False. ``yes``: the number of the move that waits."""
        with self.cond:
            for k, v in what.items():
                setattr(self, k, v)
            self.cond.notify_all()

    def shut(self) -> None:
        self.let(open=not self.arms)

    def stop(self, reason: str) -> list[str]:
        """The arms first, and all of them: whichever moves stops where it is. Then whoever waits here hears it. What each arm did."""
        self.stopped = self.stopped or reason
        said: list[str] = []

        def one(k, s):
            for last in (False, True):
                try:
                    did = (self._way_to_stop(self.arms[k]) if last else s).stop()                                 # that way broke: a new one
                    return said.append(f"arm {k} " + (f"stopped in {did['s']:.1f} s ({did['how']}), its hand went on for {did['hand_mm']:.0f} mm" if did.get("hand_mm", 0) > 0.5 else "stands still"))
                except Exception as e:                           # whatever it is: say what's left to do
                    if last:
                        said.append(f"ARM {k} DIDN'T TAKE THE STOP ({e}). Now: RB on the Xbox pad, or its power switch (then it comes down)")
        threads = [threading.Thread(target=one, args=x, daemon=True) for x in list(self.stops.items())]
        for t in threads:
            t.start()
        with self.cond:
            self.cond.notify_all()
        for t in threads:
            t.join(10)
        for text in said:
            self.say(text)
        return said

    # -------------------------------------------------------------- what the runner asks
    @contextlib.contextmanager
    def __call__(self, what: str, seat: int | None = None, **about):
        with self.cond:
            if what == "look":
                while self.paused and not self.stopped:
                    self.cond.wait(0.5)
                if self.stopped:
                    raise TableStopped(self.stopped)
            elif what == "ask":
                t = about["turn"]
                self.turns[seat] = {"number": t.number, "system": t.system, "text": t.text, "picture": t.kept.get("picture", {}).get("file"), "calls": None, "since": time.time()}
            else:
                if what == "move":
                    self.turns.setdefault(seat, {})["calls"] = about["calls"]
                else:
                    self.turns = {}                              # that game is over
                if w := self._move(seat, *about["args"]) if what == "move" else self._back():
                    self._wait(w)
                    self.moving = w
        try:
            yield
        finally:
            with self.cond:
                self.moving = None

    def _move(self, seat: int, first, to: str) -> dict:
        """What's about to move: {seat, arm, cube, start, end}. Arms like the real ones may find no way and take another cube: this is their first choice."""
        where = self.table.where()
        cube, arm = first if isinstance(first, str) else None, 0
        if self.arms:
            with contextlib.suppress(Exception):                 # arm 0: nobody knows before it moves, and then it asks (``may``)
                from fourarms.plan import far

                m = self.table.mover
                cube, arm = (cube, min(m.hands(seat), key=lambda a: far(a, where[cube]) + far(a, to))) if cube else m.choices(seat, to, where)[0]
        else:
            helped = getattr(self.table, "helped", False)
            cube, arm = (cube, helper(to) if helped and seat == 1 else seat) if cube else pick(where, seat, to, helped)
        return {"kind": "move", "seat": seat, "arm": arm, "cube": cube, "start": where.get(cube), "end": to}

    def _back(self) -> dict | None:
        """The cubes go back. Only arms like the real ones take time and room for it: nobody has to say yes to the others."""
        n = sum(p != HOME[c] for c, p in self.table.where().items())
        return {"kind": "back", "seat": None, "arm": None, "cubes": n} if n and self.arms else None

    def _wait(self, w: dict) -> None:
        """Until somebody lets this through."""
        self.n += 1
        w["id"], self.wants = self.n, w
        try:
            while not self.stopped and (not self.open or self.paused or self.one and self.yes != w["id"] or self.arms and not self.watched()):
                self.cond.wait(0.25)
        finally:
            self.wants = None
        if self.stopped:
            raise TableStopped(self.stopped)

    # -------------------------------------------------------------- what an arm asks
    def may(self, arm: int) -> None:
        """An arm is about to move: only in a move that somebody let through, and only the arm that was named. Another one asks again."""
        from edwin_real.driver import ArmError

        with self.cond:
            if self.stopped:
                raise ArmError(self.stopped)
            if self.moving is None:
                raise ArmError("nobody let it move: the door is closed")
            if self.moving["arm"] not in (None, arm):
                w = {**self.moving, "arm": arm, "cube": None, "start": None, "instead": self.moving["arm"]}
                try:
                    self._wait(w)
                except TableStopped as e:
                    raise ArmError(e.reason) from None
                self.moving = w

    # -------------------------------------------------------------- what the page shows
    def state(self) -> dict:
        with self.cond:
            return {"arms": sorted(self.arms), "open": self.open, "one": self.one, "paused": self.paused, "stopped": self.stopped, "wants": self.wants, "moving": self.moving,
                    "watched": bool(self.watched()), "turns": {k: {**t, "since": round(time.time() - t["since"])} if "since" in t else t for k, t in self.turns.items()}}


__all__ = ["Door", "Held"]

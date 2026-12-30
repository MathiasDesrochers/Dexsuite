"""The long test: every camera films together, somebody shakes the cables; how many frames are missing?

    python -m edwin_real cameras --test 60          # minutes

Every camera films (only the last films are kept), and once a minute each one is asked for a picture, as a game would.
A camera that comes back by itself after its cable was shaken is counted, and named.
"""

from __future__ import annotations

import json
import os
import time

from edwin_real.webcam import CameraError

KEEP = 2                         # films of 5 minutes kept of each camera


def run(cams, minutes: float, folder: str, say=print, every: float = 60.0) -> dict:
    """``cams``: started. Ctrl+C ends it early and still counts."""
    import sys

    os.makedirs(folder, exist_ok=True)
    seats = list(cams.keepers)
    t0, start = time.monotonic(), cams.state()
    cams.film(folder, keep=KEEP)
    asked, late, failed, last = 0, [], [], {s: start[str(s)]["restarts"] for s in seats}
    try:
        n = 0
        while time.monotonic() - t0 < 60 * minutes:
            n += 1
            while time.monotonic() - t0 < min(n * every, 60 * minutes):
                time.sleep(0.2)
                for s, x in cams.state().items():
                    k = int(s) if s.isdigit() else s
                    if x["restarts"] != last[k]:
                        last[k] = x["restarts"]
                        say(f"  {(time.monotonic() - t0) / 60:5.1f} min: camera {s} was started again ({x['restarts']} times so far)")
            for s in seats:
                asked += 1
                t = time.time()
                try:
                    shot = cams.take(s)
                    late.append(time.time() - t)
                    if shot.began < shot.asked:
                        failed.append(f"camera {s}: a picture older than its request")
                except CameraError as e:
                    failed.append(str(e))
            say(f"  {(time.monotonic() - t0) / 60:5.1f} min: " + ", ".join(
                f"{s} {x['frames'] - start[s]['frames']} ({x['missing'] - start[s]['missing']} missing)" for s, x in cams.state().items()))
    except KeyboardInterrupt:
        say("ended by Ctrl+C")
    secs, end = time.monotonic() - t0, cams.state()
    cams.film(None)
    out = {"minutes": round(secs / 60, 2), "pictures_asked": asked, "failed": failed,
           "slowest_picture_s": round(max(late, default=0), 2), "python": sys.version.split()[0], "cameras": {}}
    for s in seats:
        a, b, fps = start[str(s)], end[str(s)], cams.modes[s][1]
        n = b["frames"] - a["frames"]
        out["cameras"][str(s)] = {"frames": n, "due": round(secs * fps), "per_s": round(n / secs, 2), "missing": b["missing"] - a["missing"],
                                  "started_again": b["restarts"] - a["restarts"], "film_lost": b["film_lost"], "state": b["state"]}
    with open(os.path.join(folder, "test.json"), "w") as f:
        json.dump(out, f, indent=1)
    for s, x in out["cameras"].items():
        say(f"camera {s}: {x['frames']} frames of about {x['due']}, {x['missing']} missing, started again {x['started_again']} times")
    say(f"{asked} pictures asked, {len(failed)} not given; the slowest took {out['slowest_picture_s']} s. Kept in {folder}")
    return out

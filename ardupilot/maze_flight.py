"""Fly ArduCopter SITL through a maze. The tiny LM chooses every move.

    1. Start the simulator ("SITL + MAVProxy Baslat"; scripts connect on udpin:127.0.0.1:14560).
    2. python ardupilot/maze_flight.py --maze 1            # one of the three test mazes below
       python ardupilot/maze_flight.py --maze 1 --runs 5   # five flights, one log per flight
       python ardupilot/maze_flight.py --maze 2 --dry-run  # no simulator: walk the maze on paper

The maze is virtual (SITL has no obstacles): its walls are line segments on the ground, CELL metres
apart. In every cell the script
  1. reads the drone's real position from SITL,
  2. "measures" the four directions with simulated range sensors (a ray from that position to the
     nearest wall; open if the wall is further than 0.75 cell),
  3. writes one sentence for the tiny LM, e.g. "north open, east wall, south visited, west wall. goal 2 north 3 west",
  4. the tiny LM answers north / east / south / west (if the drone is in exactly the same situation
     again, the direction is drawn from the LM's own probabilities, so it cannot circle forever),
  5. safety check (the only rule outside the LM): a move into a wall, or an answer that is not a
     direction, is refused and replaced by the least visited open way. Refusals are counted.
  6. the course's kontrol.goto() flies to the centre of the next cell.
The drone knows where the exit is (like a GPS waypoint), not where the walls are.
When it reaches the exit cell it lands. If it needs more than 4 x cells moves it lands where it is.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tinyllm.maze import DIRS, DELTA, MazeRun, greedy_rule, make_maze, maze_prompt, wall_follower  # noqa: E402

CELL = 10.0   # metres between cell centres
ALT = 10.0    # flight altitude in metres
SENSE = 0.75  # a wall closer than SENSE * CELL is seen as "wall"

# The three test mazes flown in SITL. Seeds are outside the training seeds (tinyllm/maze.py).
# Chosen before any LM flight by one rule: the first seed from 500001 up whose shortest path is at
# least 4 moves longer than the straight-line (Manhattan) distance, i.e. the drone must make a detour
# away from the exit.
TEST_MAZES = {1: dict(width=5, height=5, seed=500002, loops=0.0),
              2: dict(width=6, height=6, seed=500002, loops=0.1),
              3: dict(width=8, height=8, seed=500001, loops=0.1)}


def test_maze(n):
    return make_maze(**TEST_MAZES[n])


# --------------------------------------------------------------------------- geometry (metres)
def to_metres(maze, cell):
    """(north, east) of a cell centre, relative to the start cell."""
    return (cell[1] - maze.start[1]) * CELL, (cell[0] - maze.start[0]) * CELL


def wall_segments_m(maze):
    """Walls as ((n0, e0), (n1, e1)) in metres relative to the start cell centre."""
    out = []
    for (x0, y0), (x1, y1) in maze.walls():
        out.append((((y0 - maze.start[1]) * CELL, (x0 - maze.start[0]) * CELL),
                    ((y1 - maze.start[1]) * CELL, (x1 - maze.start[0]) * CELL)))
    return out


def _ray_hit(p, d, a, b):
    """Distance along ray p + t*d (t >= 0) to segment ab, or None."""
    (pn, pe), (dn, de) = p, d
    (an, ae), (bn, be) = a, b
    sn, se = bn - an, be - ae
    den = dn * se - de * sn
    if abs(den) < 1e-9:
        return None
    t = ((an - pn) * se - (ae - pe) * sn) / den
    u = ((an - pn) * de - (ae - pe) * dn) / den
    return t if t >= 0 and 0 <= u <= 1 else None


def sense(walls, pos):
    """Simulated range sensors: {direction: True if open} from the real position (north, east)."""
    out = {}
    for d in DIRS:
        ex, ny = DELTA[d]
        hits = [h for a, b in walls for h in [_ray_hit(pos, (ny, ex), a, b)] if h is not None]
        out[d] = (min(hits) if hits else math.inf) > SENSE * CELL
    return out


def clearance(walls, pos):
    """Distance (m) from a position to the nearest wall."""
    best = math.inf
    for (an, ae), (bn, be) in walls:
        sn, se = bn - an, be - ae
        L = sn * sn + se * se
        t = max(0.0, min(1.0, ((pos[0] - an) * sn + (pos[1] - ae) * se) / L)) if L else 0.0
        best = min(best, math.hypot(pos[0] - (an + t * sn), pos[1] - (ae + t * se)))
    return best


# --------------------------------------------------------------------------- brains
def make_brain(name, parser=None, seed=0):
    if name == "lm":
        from tinyllm.maze import LMPilot
        from tinyllm.runtime import CommandParser
        return LMPilot(parser or CommandParser(), seed=seed)
    return {"greedy": greedy_rule, "wall": wall_follower}[name]


def dry_run(maze, brain):
    if hasattr(brain, "reset"):
        brain.reset()
    run = MazeRun(maze)
    res = run.run(brain)
    print(maze.ascii(run.path))
    for d in run.decisions:
        print(f"  {d['cell']}: {d['prompt']}  ->  {d['answer']}{'' if d['safe'] else '  (refused by safety check)'}")
    print(res)
    return res


# --------------------------------------------------------------------------- flying
def fly_maze(k, maze, brain, log, budget=None):
    """One flight with the course kontrol.py. Returns a result dict. Lands on success, on budget
    overrun and on any error in the air (failsafe)."""
    from llm_flight import FlightError, current_position, failsafe_land, wait_for_altitude
    walls = wall_segments_m(maze)
    run = MazeRun(maze, max_steps=budget)
    if hasattr(brain, "reset"):
        brain.reset()
    n0, e0 = current_position(k)
    t0 = time.time()
    k.set_mode("GUIDED")
    k.arm()
    try:
        log.target = (round(n0, 2), round(e0, 2), ALT)
        k.takeoff(ALT)
        wait_for_altitude(k, 0.9 * ALT)
        while run.cell != maze.goal and len(run.path) <= run.max_steps:
            n, e = current_position(k)
            sensed = sense(walls, (n - n0, e - e0))
            d = run.step(brain, sensed)
            run.decisions[-1]["sensed"] = sensed
            tn, te = to_metres(maze, run.cell)
            log.step = len(run.path) - 1
            log.target = (round(n0 + tn, 2), round(e0 + te, 2), ALT)
            k.goto(north=n0 + tn, east=e0 + te, altitude=ALT)
            print(f"[maze] step {log.step:3d}: {run.decisions[-1]['prompt']} -> {d}")
        log.target = (log.target[0], log.target[1], 0.0)
        k.land()
    except KeyboardInterrupt:
        failsafe_land(k, "stopped by the user (Ctrl+C)")
        raise FlightError("stopped by the user, failsafe landing") from None
    except Exception as e:  # noqa: BLE001
        landed = failsafe_land(k, f"maze step {len(run.path) - 1} failed: {e}")
        raise FlightError(f"maze step failed ({e}); failsafe landing {'done' if landed else 'FAILED'}") from e
    return run, n0, e0, time.time() - t0


def path_clearance(csv_path, walls, n0, e0, alt_min=ALT * 0.8):
    """Smallest distance to any wall over the logged path while the drone was at flight altitude."""
    import csv
    best = math.inf
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if float(row["alt"]) >= alt_min:
                best = min(best, clearance(walls, (float(row["north"]) - n0, float(row["east"]) - e0)))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maze", type=int, default=1, choices=sorted(TEST_MAZES))
    ap.add_argument("--brain", default="lm", choices=["lm", "greedy", "wall"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="no simulator: walk the maze in Python only")
    ap.add_argument("--out", default="maze_logs", help="folder for flight logs")
    a = ap.parse_args()
    maze = test_maze(a.maze)
    brain = make_brain(a.brain)
    if a.dry_run:
        dry_run(maze, brain)
        return

    from llm_flight import FlightError, FlightLog, request_position_stream, wait_for_vehicle
    print("[sim] connecting to ArduCopter SITL on udpin:127.0.0.1:14560 ...")
    import kontrol as k  # the course starter code: connects to the simulator on import
    wait_for_vehicle(k)
    request_position_stream(k)
    os.makedirs(a.out, exist_ok=True)
    walls = wall_segments_m(maze)
    for i in range(1, a.runs + 1):
        name = f"maze{a.maze}_{a.brain}_{i:02d}"
        log = FlightLog(k.vehicle, os.path.join(a.out, name + ".csv"))
        if hasattr(brain, "cache"):  # every flight asks the LM again; nothing is carried over
            brain.cache, brain.timing, brain.sampled = {}, [], 0
        try:
            run, n0, e0, seconds = fly_maze(k, maze, brain, log)
            ok = run.cell == maze.goal
        except (FlightError, RuntimeError) as e:  # RuntimeError before arming: nothing took off
            print(f"[error] {e}")
            run, ok, seconds, n0, e0 = None, False, None, 0.0, 0.0
        finally:
            log.close()
        result = {"maze": a.maze, "brain": a.brain, "run": i, "reached_exit": ok,
                  "moves": None if run is None else len(run.path) - 1,
                  "shortest": maze.distances()[maze.start],
                  "refused_by_safety_check": None if run is None else run.overrides,
                  "flight_seconds": None if seconds is None else round(seconds, 1),
                  "min_wall_clearance_m": round(path_clearance(log.path, walls, n0, e0), 2) if run else None,
                  "lm_ms_mean": round(sum(brain.timing) / len(brain.timing), 1) if getattr(brain, "timing", None) else None,
                  "lm_sampled_in_repeated_situations": getattr(brain, "sampled", None),
                  "path": None if run is None else run.path,
                  "decisions": None if run is None else [
                      {k2: v for k2, v in d.items() if k2 != "cell"} | {"cell": list(d["cell"])} for d in run.decisions]}
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(result, f, indent=1)
        print(f"[done] {name}: exit reached={ok}, moves={result['moves']} (shortest {result['shortest']}), "
              f"clearance {result['min_wall_clearance_m']} m, {result['flight_seconds']} s")
        if hasattr(brain, "timing"):
            brain.timing.clear()
            brain.sampled = 0
        time.sleep(3)


if __name__ == "__main__":
    main()

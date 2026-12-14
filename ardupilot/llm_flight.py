"""Fly a sentence: text command -> tiny LM -> path -> ArduCopter SITL (course starter code).

    1. Start the simulator with the course shortcut "SITL + MAVProxy Baslat"
       (ArduCopter SITL + MAVProxy; scripts connect on udpin:127.0.0.1:14560).
    2. python ardupilot/llm_flight.py "fly a 20 meter square at 10 meters then land"

    python ardupilot/llm_flight.py --dry-run "10 metre yukseklikte 20 metre kare ciz"
        (no simulator needed: only shows what the tiny LM planned)

The flying itself is done by the course's own kontrol.py (set_mode, arm, takeoff,
goto, land), which we import unchanged. The tiny LM only decides *where* to fly.
Every position message the drone sends is written to a CSV log, so the flown path
can be compared with the planned one (ardupilot/plot_flight.py).

Directions: "forward" = north, "left" = west, as seen from where the drone starts.
"""
import argparse
import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tinyllm.dsl import _shape_points  # noqa: E402
from tinyllm.runtime import CommandParser  # noqa: E402

DEFAULT_ALT = 10.0   # metres, used when the sentence does not say a height (same as kontrol.py)
MIN_ALT = 2.0        # never fly lower than this before landing
POINT_SPACING = 5.0  # metres between path points on long straight legs
MIN_POINT_GAP = 2.0  # metres: closer circle points are merged


# --------------------------------------------------------------------------- planning
def plan_to_steps(actions, default_alt=DEFAULT_ALT):
    """JSON plan from the tiny LM -> flight steps for kontrol.py.

    Positions are (north, east) in metres relative to the start point.
    Steps: ("takeoff", alt) | ("goto", north, east, alt) | ("hover", seconds) | ("land",)
    """
    fwd, left, alt = 0.0, 0.0, default_alt
    if actions and actions[0]["type"] == "takeoff":
        alt = max(MIN_ALT, actions[0]["z"])
        actions = actions[1:]
    steps = [("takeoff", alt)]

    def go(nf, nl, nz):
        nonlocal fwd, left, alt
        dist = math.dist((fwd, left, alt), (nf, nl, nz))
        n = max(1, math.ceil(dist / POINT_SPACING))
        for k in range(1, n + 1):
            f = k / n
            pf, pl, pz = fwd + (nf - fwd) * f, left + (nl - left) * f, alt + (nz - alt) * f
            steps.append(("goto", round(pf, 2), round(-pl, 2) + 0.0, round(pz, 2)))  # left -> -east
        fwd, left, alt = nf, nl, nz

    for a in actions:
        t = a["type"]
        if t == "stay":             # "do not land": end with the drone hovering
            steps.append(("stay",))
            break
        if t == "takeoff":          # a second height in the sentence: climb / descend to it
            go(fwd, left, max(MIN_ALT, a["z"]))
        elif t == "hover":
            steps.append(("hover", a["seconds"]))
        elif t == "land":
            steps.append(("land",))
            break
        elif t == "goto":
            go(a["x"], a["y"], alt)
        elif t == "move":
            d = a["dist"]
            df, dl, dz = {"forward": (d, 0, 0), "back": (-d, 0, 0), "left": (0, d, 0),
                          "right": (0, -d, 0), "up": (0, 0, d), "down": (0, 0, -d)}[a["dir"]]
            go(fwd + df, left + dl, max(MIN_ALT, alt + dz))
        elif t == "shape":
            pts = _shape_points(a, fwd, left)
            last = (fwd, left)
            for i, (pf, pl) in enumerate(pts):
                # kontrol.goto counts a point as reached within 1 m, so points closer
                # than MIN_POINT_GAP (dense circle points) are skipped, except the last one
                if math.dist(last, (pf, pl)) >= MIN_POINT_GAP or i == len(pts) - 1:
                    go(pf, pl, alt)
                    last = (pf, pl)
    return steps


def describe(steps):
    out = []
    for s in steps:
        if s[0] == "goto":
            out.append(f"goto(north={s[1]:g}, east={s[2]:g}, altitude={s[3]:g})")
        elif s[0] == "takeoff":
            out.append(f"takeoff({s[1]:g})")
        elif s[0] == "hover":
            out.append(f"hover {s[1]:g} s")
        elif s[0] == "stay":
            out.append("(no land: keep hovering)")
        else:
            out.append("land()")
    return out


# --------------------------------------------------------------------------- flying
class FlightLog:
    """Wraps vehicle.recv_match so every position the course code reads is also logged."""

    def __init__(self, vehicle, path):
        self.vehicle, self.path = vehicle, path
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "north", "east", "alt", "target_north", "target_east", "target_alt", "step"])
        self.target, self.step, self.t0 = (0.0, 0.0, 0.0), 0, time.time()
        self._recv = vehicle.recv_match
        vehicle.recv_match = self.recv_match

    def recv_match(self, *args, **kwargs):
        msg = self._recv(*args, **kwargs)
        if msg is not None and msg.get_type() == "LOCAL_POSITION_NED":
            self.last = (msg.x, msg.y, -msg.z)
            self.w.writerow([round(time.time() - self.t0, 2), round(msg.x, 3), round(msg.y, 3), round(-msg.z, 3),
                             *self.target, self.step])
        return msg

    def close(self):
        self.vehicle.recv_match = self._recv
        self.f.close()


def request_position_stream(k, hz=10):
    """Ask for LOCAL_POSITION_NED and GLOBAL_POSITION_INT at `hz` (kontrol.py waits on both)."""
    for msg_id in (32, 33):  # LOCAL_POSITION_NED, GLOBAL_POSITION_INT
        k.vehicle.mav.command_long_send(k.vehicle.target_system, k.vehicle.target_component,
                                        k.dialect.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msg_id, 1e6 / hz, 0, 0, 0, 0, 0)


def current_position(k, timeout=10):
    msg = k.vehicle.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=timeout)
    if msg is None:
        raise RuntimeError("No LOCAL_POSITION_NED from the drone. Is the simulator running?")
    return msg.x, msg.y


def wait_for_vehicle(k, timeout=10):
    """kontrol.py's wait_heartbeat() can return MAVProxy's heartbeat (system 0). Wait until
    pymavlink has locked onto the drone itself, so goto() messages reach it."""
    end = time.time() + timeout
    while k.vehicle.target_system == 0 and time.time() < end:
        k.vehicle.recv_match(type="HEARTBEAT", blocking=True, timeout=1)


def wait_for_altitude(k, alt, timeout=30):
    """kontrol.takeoff() returns 1 m below the target; for low take-offs that is still on
    the ground, so wait a little more before the first goto()."""
    end = time.time() + timeout
    while time.time() < end:
        msg = k.vehicle.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=1)
        if msg is not None and -msg.z >= alt:
            return


class FlightError(RuntimeError):
    """A step failed in the air. The drone was told to land where it is (failsafe)."""


def failsafe_land(k, reason):
    """Something went wrong after take-off: land where we are, never leave the drone flying blind."""
    print(f"[failsafe] {reason} -> landing where the drone is now.")
    try:
        k.land()
        return True
    except Exception as e:  # noqa: BLE001  (landing can fail too, e.g. the link is gone)
        print(f"[failsafe] landing command failed as well ({e}). Take over in MAVProxy: mode LAND or RTL.")
        return False


def fly(k, steps, log, land_at_end=True):
    """Runs the steps with kontrol.py. Positions are shifted to where the drone is now.

    Failure handling: no position from the drone -> stop before arming. Arming refused ->
    stop, nothing flew. Any error or Ctrl+C after arming -> failsafe landing, then FlightError.
    """
    n0, e0 = (round(v, 2) for v in current_position(k))
    t_start = time.time()
    k.set_mode("GUIDED")
    k.arm()
    try:
        for i, s in enumerate(steps, 1):
            log.step = i
            if s[0] == "takeoff":
                log.target = (round(n0, 2), round(e0, 2), s[1])
                k.takeoff(s[1])
                wait_for_altitude(k, 0.9 * s[1])
            elif s[0] == "goto":
                log.target = (round(n0 + s[1], 2), round(e0 + s[2], 2), s[3])
                k.goto(north=n0 + s[1], east=e0 + s[2], altitude=s[3])
            elif s[0] == "hover":
                end = time.time() + s[1]
                while time.time() < end:
                    k.vehicle.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=1)
            elif s[0] == "land":
                log.target = (log.target[0], log.target[1], 0.0)
                k.land()
                return time.time() - t_start
            elif s[0] == "stay":
                print("The sentence said not to land: the drone keeps hovering in GUIDED mode.")
                return time.time() - t_start
    except KeyboardInterrupt:
        failsafe_land(k, "stopped by the user (Ctrl+C)")
        raise FlightError("stopped by the user, failsafe landing") from None
    except Exception as e:  # noqa: BLE001
        log.target = (log.target[0], log.target[1], 0.0)
        landed = failsafe_land(k, f"step {log.step} failed: {e}")
        raise FlightError(f"step {log.step} failed ({e}); failsafe landing {'done' if landed else 'FAILED'}") from e
    if land_at_end:
        print("The sentence did not say 'land': landing for safety (use --stay to keep hovering).")
        log.target = (log.target[0], log.target[1], 0.0)
        k.land()
    return time.time() - t_start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="*", help="what the drone should do, in English or Turkish")
    ap.add_argument("--dry-run", action="store_true", help="only show the plan, do not connect")
    ap.add_argument("--stay", action="store_true", help="keep hovering at the end if the sentence has no 'land'")
    ap.add_argument("--log", default="flight_log.csv", help="CSV file for the flown path")
    a = ap.parse_args()
    command = " ".join(a.command) or input("Drone command: ")

    parser = CommandParser()
    plan = parser.drone(command)
    print(f'[tiny LM] "{command}"')
    print(f"[tiny LM] -> {plan['dsl']}   ({plan['source']}, {plan['ms']} ms, {parser.lm.n_params:,} parameters)")
    if plan.get("refused"):
        print("[safety] Refused: the drone will not fly this command.")
        return
    steps = plan_to_steps(plan["actions"])
    print(f"[planner] {len(steps)} steps for kontrol.py:")
    for line in describe(steps):
        print("           " + line)
    if a.dry_run:
        return

    print("[sim] connecting to ArduCopter SITL on udpin:127.0.0.1:14560 ...")
    import kontrol as k  # the course starter code: connects to the simulator on import

    wait_for_vehicle(k)
    request_position_stream(k)
    log = FlightLog(k.vehicle, a.log)
    try:
        seconds = fly(k, steps, log, land_at_end=not a.stay)
    except FlightError as e:
        print(f"[error] {e}. Path so far saved to {a.log}.")
        sys.exit(1)
    finally:
        log.close()
    print(f"[done] flight finished in {seconds:.0f} s, path saved to {a.log} "
          f"(plot: python ardupilot/plot_flight.py {a.log})")


if __name__ == "__main__":
    main()

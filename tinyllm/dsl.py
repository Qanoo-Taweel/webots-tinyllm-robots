"""The small command language (DSL) that the tiny LM writes.

The model never writes raw JSON, because short outputs are easier for a
260K-parameter model to learn. It writes a compact DSL such as

    takeoff 1.5;square 2 x2;land

and this file turns that into a JSON plan and then into 3D waypoints.
"""
import json
import math
import re

SHAPES = {"square", "triangle", "circle", "rect"}
MOVES = {"forward", "back", "left", "right", "up", "down"}
NUM = r"-?\d+(?:\.\d+)?"

STEP_RE = re.compile(
    rf"^(?:"
    rf"(?P<takeoff>takeoff) (?P<tz>{NUM})"
    rf"|(?P<land>land)"
    rf"|(?P<stay>stay)"
    rf"|(?P<hover>hover) (?P<ht>{NUM})"
    rf"|(?P<move>forward|back|left|right|up|down) (?P<md>{NUM})"
    rf"|(?P<goto>goto) (?P<gx>{NUM}) (?P<gy>{NUM})"
    rf"|(?P<rect>rect) (?P<rw>{NUM}) (?P<rh>{NUM})(?: x(?P<rr>\d+))?"
    rf"|(?P<shape>square|triangle|circle) (?P<ss>{NUM})(?: x(?P<sr>\d+))?"
    rf")$"
)

# Safety limits checked by the validator (metres / seconds).
# Wide enough for the professor's ArduCopter SITL examples (10 m altitude, 20 m legs),
# small enough to stay inside the SITL geofence (FENCE_RADIUS 150 m in copter.parm).
LIMITS = {"size": (0.2, 50.0), "alt": (0.3, 30.0), "move": (0.1, 50.0), "hover": (0.0, 30.0), "goto": 50.0}


class PlanError(ValueError):
    pass


class LimitError(PlanError):
    """The plan is well formed but breaks a safety limit: the drone must refuse it."""


REJECT = "reject"  # the model's answer for a command the drone must not or cannot do


def fmt(x):
    """Format numbers the same way everywhere: 2 not 2.0, 1.5 stays 1.5."""
    x = round(float(x), 2)
    return str(int(x)) if x == int(x) else f"{x:g}"


def parse_dsl(text):
    """DSL string -> list of action dicts. Raises PlanError if anything is invalid."""
    text = text.strip()
    if not text:
        raise PlanError("empty plan")
    if text == REJECT:
        return [{"type": "reject"}]
    actions = []
    for raw in text.split(";"):
        step = raw.strip()
        m = STEP_RE.match(step)
        if not m:
            raise PlanError(f"bad step: {step!r}")
        g = m.groupdict()
        if g["takeoff"]:
            actions.append({"type": "takeoff", "z": float(g["tz"])})
        elif g["land"]:
            actions.append({"type": "land"})
        elif g["stay"]:
            actions.append({"type": "stay"})  # "do not land": keep hovering at the end
        elif g["hover"]:
            actions.append({"type": "hover", "seconds": float(g["ht"])})
        elif g["move"]:
            actions.append({"type": "move", "dir": g["move"], "dist": float(g["md"])})
        elif g["goto"]:
            actions.append({"type": "goto", "x": float(g["gx"]), "y": float(g["gy"])})
        elif g["rect"]:
            actions.append({"type": "shape", "name": "rect", "w": float(g["rw"]), "h": float(g["rh"]),
                            "repeat": int(g["rr"] or 1)})
        else:
            key = "radius" if g["shape"] == "circle" else "size"
            actions.append({"type": "shape", "name": g["shape"], key: float(g["ss"]),
                            "repeat": int(g["sr"] or 1)})
    validate(actions)
    return actions


def validate(actions):
    lo, hi = LIMITS["size"]
    types = [a["type"] for a in actions]
    if "stay" in types and ("land" in types or types[-1] != "stay"):
        raise PlanError("'stay' must be the last step and cannot be used with 'land'")
    for a in actions:
        t = a["type"]
        if t == "takeoff" and not LIMITS["alt"][0] <= a["z"] <= LIMITS["alt"][1]:
            raise LimitError(f"altitude {a['z']} out of range")
        if t == "hover" and not LIMITS["hover"][0] <= a["seconds"] <= LIMITS["hover"][1]:
            raise LimitError("hover too long")
        if t == "move" and not LIMITS["move"][0] <= a["dist"] <= LIMITS["move"][1]:
            raise LimitError("move distance out of range")
        if t == "goto" and max(abs(a["x"]), abs(a["y"])) > LIMITS["goto"]:
            raise LimitError("goto outside the arena")
        if t == "shape":
            for k in ("size", "radius", "w", "h"):
                if k in a and not lo <= a[k] <= hi:
                    raise LimitError(f"{k} {a[k]} out of range")
            if not 1 <= a["repeat"] <= 5:
                raise LimitError("repeat out of range")
    if [a["type"] for a in actions].count("takeoff") > 1:
        raise PlanError("more than one takeoff")


def to_json(actions):
    return json.dumps({"actions": actions})


def _shape_points(a, x, y):
    name = a["name"]
    if name == "square":
        s = a["size"]
        pts = [(x + s, y), (x + s, y + s), (x, y + s), (x, y)]
    elif name == "rect":
        w, h = a["w"], a["h"]
        pts = [(x + w, y), (x + w, y + h), (x, y + h), (x, y)]
    elif name == "triangle":
        s = a["size"]
        pts = [(x + s, y), (x + s / 2, y + s * math.sqrt(3) / 2), (x, y)]
    else:  # circle that starts and ends at the current point, centre to the left
        r = a["radius"]
        cx, cy = x, y + r
        n = max(12, int(2 * math.pi * r / 0.4))
        pts = [(cx + r * math.sin(2 * math.pi * k / n), cy - r * math.cos(2 * math.pi * k / n)) for k in range(1, n + 1)]
    return pts * a.get("repeat", 1)


def to_waypoints(actions, start=(0.0, 0.0), default_alt=1.0, spacing=0.5):
    """Action list -> list of waypoints (x, y, z, hold_seconds).

    Frame: +x is 'forward', +y is 'left' (the drone's start heading).
    A takeoff is added automatically if the plan does not start with one.
    The drone lands only if the plan says 'land'; otherwise it hovers at the end.
    """
    x, y = start
    z = default_alt
    wps = []
    if not actions or actions[0]["type"] != "takeoff":
        actions = [{"type": "takeoff", "z": default_alt}] + list(actions)

    def go(nx, ny, nz, hold=0.0):
        nonlocal x, y, z
        d = math.dist((x, y, z), (nx, ny, nz))
        n = max(1, int(math.ceil(d / spacing)))
        for k in range(1, n + 1):
            f = k / n
            wps.append((x + (nx - x) * f, y + (ny - y) * f, z + (nz - z) * f, hold if k == n else 0.0))
        x, y, z = nx, ny, nz

    for a in actions:
        t = a["type"]
        if t == "takeoff":
            z = a["z"]
            wps.append((x, y, z, 1.0))
        elif t == "land":
            go(x, y, 0.0)
        elif t in ("stay", "reject"):
            pass
        elif t == "hover":
            wps.append((x, y, z, a["seconds"]))
        elif t == "goto":
            go(a["x"], a["y"], z)
        elif t == "move":
            d = a["dist"]
            dx, dy, dz = {"forward": (d, 0, 0), "back": (-d, 0, 0), "left": (0, d, 0),
                          "right": (0, -d, 0), "up": (0, 0, d), "down": (0, 0, -d)}[a["dir"]]
            go(x + dx, y + dy, max(0.3, z + dz))
        elif t == "shape":
            for px, py in _shape_points(a, x, y):
                go(px, py, z)
    return wps


# ---------------------------------------------------------------------------
# Rule-based baseline (regular expressions). Used as the comparison in the
# evaluation and as the fallback if the LM output fails validation.
# ---------------------------------------------------------------------------
_WORDS = {"half a": 0.5, "one and a half": 1.5, "two and a half": 2.5, "one": 1, "two": 2, "three": 3,
          "four": 4, "five": 5, "six": 6}


def _first_num(s):
    s = s.replace(",", ".")
    m = re.search(NUM, s)
    if m:
        return float(m.group())
    for w, v in _WORDS.items():
        if re.search(rf"\b{w}\b", s):
            return float(v)
    return None


def regex_baseline(text):
    """A hand-written parser for English commands with digits. Returns DSL or None."""
    text = text.lower()
    steps = []
    alt = re.search(rf"at ({NUM}|{'|'.join(_WORDS)})\s*(?:m|meters?|metres?)?\s*(?:high|height|altitude)?", text)
    if alt:
        v = _first_num(alt.group(1))
        steps.append(f"takeoff {fmt(v)}")
        text = text.replace(alt.group(0), " ")
    for part in re.split(r"\bthen\b|\band\b|,|\bafter that\b", text):
        p = part.strip()
        if not p:
            continue
        n = _first_num(p)
        rep = ""
        if "twice" in p:
            rep = " x2"
        if "take off" in p or "takeoff" in p:
            steps.append(f"takeoff {fmt(n or 1)}")
        elif "land" in p:
            steps.append("land")
        elif "hover" in p or "wait" in p:
            steps.append(f"hover {fmt(n or 2)}")
        elif "square" in p and n:
            steps.append(f"square {fmt(n)}{rep}")
        elif "triangle" in p and n:
            steps.append(f"triangle {fmt(n)}{rep}")
        elif "circle" in p and n:
            steps.append(f"circle {fmt(n)}{rep}")
        elif any(k in p for k in ("forward", "ahead")) and n:
            steps.append(f"forward {fmt(n)}")
        elif "back" in p and n:
            steps.append(f"back {fmt(n)}")
        elif "left" in p and n:
            steps.append(f"left {fmt(n)}")
        elif "right" in p and n:
            steps.append(f"right {fmt(n)}")
        elif ("up" in p or "climb" in p) and n:
            steps.append(f"up {fmt(n)}")
        elif ("down" in p or "descend" in p) and n:
            steps.append(f"down {fmt(n)}")
    return ";".join(steps) or None

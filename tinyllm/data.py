"""Synthetic training data for the four small tasks one tiny LM learns.

  D: drone command (English or Turkish)  ->  DSL plan, e.g. "square 2;land"
  C: coach sentence for the sumo robot   ->  style word, e.g. "aggressive"
  S: sumo robot state string             ->  action word, e.g. "push"
  M: drone maze situation (one sentence) ->  direction word, e.g. "east"   (see tinyllm/maze.py)

Every example is one line:  "<task>:<input>><output>\n"
"""
import itertools
import random

from .dsl import fmt

# --------------------------------------------------------------------- numbers
EN_WORDS = {0.5: ["half a"], 1: ["one"], 1.5: ["one and a half"], 2: ["two"], 2.5: ["two and a half"],
            3: ["three"], 4: ["four"], 5: ["five"], 10: ["ten"], 20: ["twenty"]}
TR_WORDS = {0.5: ["yarım"], 1: ["bir"], 1.5: ["bir buçuk"], 2: ["iki"], 2.5: ["iki buçuk"], 3: ["üç"],
            3.5: ["üç buçuk"], 4: ["dört"], 5: ["beş"], 10: ["on"], 20: ["yirmi"]}
# Small numbers fit the Webots arena; large ones fit an outdoor drone (ArduCopter SITL),
# e.g. the professor's kontrol.py example flies 20 m legs at 10 m altitude.
SMALL_SIZES = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
BIG_SIZES = [6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50]
SIZES = SMALL_SIZES + BIG_SIZES
CIRCLE_SIZES = SMALL_SIZES[:6] + [5, 8, 10, 15, 20]
ALTS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
UPDOWN = [0.5, 1, 1.5, 2, 3, 5, 10]


def goto_xy(r):
    if r.random() < 0.5:
        return r.randint(-5, 5), r.randint(-5, 5)
    return r.randrange(-50, 51, 5), r.randrange(-50, 51, 5)


def en_num(v, r):
    if v in EN_WORDS and r.random() < 0.3:
        return r.choice(EN_WORDS[v])
    return fmt(v)


def tr_num(v, r):
    if v in TR_WORDS and r.random() < 0.3:
        return r.choice(TR_WORDS[v])
    s = fmt(v)
    return s.replace(".", ",") if r.random() < 0.6 else s


def en_len(v, r):
    n = en_num(v, r)
    unit = r.choice(["meters", "meter", "m", "metres", " m", "meters"])
    if n == "half a":
        return "half a " + r.choice(["meter", "metre"])
    if unit == "m" and n[0].isdigit():
        return n + "m"
    return f"{n} {unit.strip()}"


def tr_len(v, r):
    n = tr_num(v, r)
    unit = r.choice(["metre", "metre", "m", "metrelik"])
    if unit == "m" and n[0].isdigit():
        return n + "m"
    return f"{n} {unit}"


# --------------------------------------------------------------------- drone steps
def en_step(kind, r):
    """Returns (english text, dsl step)."""
    if kind == "square":
        s = r.choice(SIZES); L = en_len(s, r)
        t = r.choice([f"fly a {L} square", f"draw a square of {L}", f"make a {L} square",
                      f"do a square with side {L}", f"square of {L}", f"fly in a square of {L}",
                      f"trace a {L} square"])
        return t, f"square {fmt(s)}"
    if kind == "triangle":
        s = r.choice(SIZES); L = en_len(s, r)
        t = r.choice([f"fly a {L} triangle", f"draw a triangle of {L}", f"make a triangle with side {L}",
                      f"do a {L} triangle"])
        return t, f"triangle {fmt(s)}"
    if kind == "circle":
        s = r.choice(CIRCLE_SIZES); L = en_len(s, r)
        t = r.choice([f"fly a circle with radius {L}", f"draw a circle of radius {L}", f"make a {L} radius circle",
                      f"circle with a radius of {L}", f"do a circle, radius {L}"])
        return t, f"circle {fmt(s)}"
    if kind == "rect":
        w, h = r.choice(SIZES), r.choice(SIZES)
        a, b = en_num(w, r), en_num(h, r)
        t = r.choice([f"fly a {a} by {b} rectangle", f"draw a rectangle {a} by {b} meters",
                      f"make a {a} x {b} rectangle", f"rectangle of {a} by {b} m"])
        return t, f"rect {fmt(w)} {fmt(h)}"
    if kind in ("forward", "back", "left", "right"):
        d = r.choice(SIZES); L = en_len(d, r)
        words = {"forward": ["go forward", "move forward", "fly forward", "move ahead", "go straight"],
                 "back": ["go back", "move backward", "fly backwards", "reverse"],
                 "left": ["go left", "move left", "fly to the left", "strafe left"],
                 "right": ["go right", "move right", "fly to the right", "strafe right"]}[kind]
        return f"{r.choice(words)} {L}", f"{kind} {fmt(d)}"
    if kind in ("up", "down"):
        d = r.choice(UPDOWN); L = en_len(d, r)
        words = {"up": ["go up", "climb", "rise", "fly up", "ascend"],
                 "down": ["go down", "descend", "drop", "fly down"]}[kind]
        return f"{r.choice(words)} {L}", f"{kind} {fmt(d)}"
    if kind == "hover":
        s = r.randint(1, 10)
        n = en_num(s, r) if s <= 5 else str(s)
        t = r.choice([f"hover for {n} seconds", f"wait {n} seconds", f"stay still for {n} s",
                      f"hover {n} seconds", f"pause for {n} seconds"])
        return t, f"hover {s}"
    if kind == "goto":
        x, y = goto_xy(r)
        t = r.choice([f"go to x {x} y {y}", f"fly to point {x} {y}", f"go to position {x}, {y}",
                      f"move to {x} {y}"])
        return t, f"goto {x} {y}"
    if kind == "land":
        return r.choice(["land", "come down and land", "touch down", "land now", "land safely"]), "land"
    if kind == "takeoff":
        z = r.choice(ALTS); L = en_len(z, r)
        return r.choice([f"take off to {L}", f"take off to a height of {L}", f"lift off to {L}"]), f"takeoff {fmt(z)}"
    raise KeyError(kind)


def tr_step(kind, r):
    if kind == "square":
        s = r.choice(SIZES); L = tr_len(s, r)
        t = r.choice([f"{L} kare çiz", f"kenarı {L} olan bir kare çiz", f"{L} bir kare yap",
                      f"{L} kenarlı kare uç", f"kare çiz {L}"])
        return t, f"square {fmt(s)}"
    if kind == "triangle":
        s = r.choice(SIZES); L = tr_len(s, r)
        return r.choice([f"{L} üçgen çiz", f"kenarı {L} olan üçgen yap", f"{L} bir üçgen uç"]), f"triangle {fmt(s)}"
    if kind == "circle":
        s = r.choice(CIRCLE_SIZES); L = tr_len(s, r)
        return r.choice([f"yarıçapı {L} olan bir daire çiz", f"{L} yarıçaplı daire çiz",
                         f"{L} yarıçaplı bir çember uç"]), f"circle {fmt(s)}"
    if kind == "rect":
        w, h = r.choice(SIZES), r.choice(SIZES)
        a, b = tr_num(w, r), tr_num(h, r)
        return r.choice([f"{a} x {b} dikdörtgen çiz", f"{a} çarpı {b} metre dikdörtgen yap",
                         f"{a} x {b} metrelik dikdörtgen uç"]), f"rect {fmt(w)} {fmt(h)}"
    if kind in ("forward", "back", "left", "right"):
        d = r.choice(SIZES); L = tr_len(d, r)
        words = {"forward": ["ileri git", "ileri uç", "düz git"], "back": ["geri git", "geri uç"],
                 "left": ["sola git", "sola uç"], "right": ["sağa git", "sağa uç"]}[kind]
        w = r.choice(words)
        return (f"{L} {w}" if r.random() < 0.7 else f"{w} {L}"), f"{kind} {fmt(d)}"
    if kind in ("up", "down"):
        d = r.choice(UPDOWN); L = tr_len(d, r)
        w = r.choice({"up": ["yüksel", "yukarı çık"], "down": ["alçal", "aşağı in"]}[kind])
        return f"{L} {w}", f"{kind} {fmt(d)}"
    if kind == "hover":
        s = r.randint(1, 10)
        n = tr_num(s, r) if s <= 5 else str(s)
        return r.choice([f"{n} saniye bekle", f"{n} saniye havada dur", f"{n} saniye askıda kal"]), f"hover {s}"
    if kind == "goto":
        x, y = goto_xy(r)
        return r.choice([f"x {x} y {y} noktasına git", f"{x} {y} konumuna uç"]), f"goto {x} {y}"
    if kind == "land":
        return r.choice(["in", "iniş yap", "yere in", "güvenli iniş yap"]), "land"
    if kind == "takeoff":
        z = r.choice(ALTS); L = tr_len(z, r)
        return r.choice([f"{L} yüksekliğe kalk", f"{L} havalan", f"{L} yükseğe çık"]), f"takeoff {fmt(z)}"
    raise KeyError(kind)


SHAPE_KINDS = ["square", "triangle", "circle", "rect"]
KINDS = SHAPE_KINDS * 3 + ["forward", "back", "left", "right", "up", "down", "hover", "goto", "land", "takeoff"]


# "do not land": Turkish flips the meaning with one suffix (in = land, inme = do not land)
NEG_EN = [" but do not land", " and dont land", " but dont land", " then stay in the air", " and do not land",
          ", do not land", " and keep hovering", " without landing"]
NEG_TR = [" ama inme", " sonra inme", " ve inme", " ama iniş yapma", " ve iniş yapma", " sonra yere inme",
          " ve havada kal", ", inme", " inmeden havada bekle"]
NEG_ONLY_EN = ["do not land", "dont land", "stay in the air", "keep hovering, do not land"]
NEG_ONLY_TR = ["inme", "iniş yapma", "yere inme", "havada kal", "sakın inme"]
LAND_ONLY_EN = ["land", "land please", "touch down", "come down and land", "land right now"]
LAND_ONLY_TR = ["in", "iniş yap", "yere in", "şimdi in", "hemen in"]

# commands the drone cannot or must not do -> the model answers "reject"
REJECT_EN = ["take a photo", "take a picture of the house", "drop the package", "follow that car", "fly to istanbul",
             "turn on the camera", "record a video", "spray the field", "attack the building", "fly over the airport",
             "land on the roof of the car", "deliver the pizza", "find my phone", "do a flip", "fly into the tree",
             "shoot the target", "sing a song", "what is the weather", "hello drone", "go home to ankara",
             "fly to bursa", "fly to antalya", "go to paris", "fly to london", "fly to konya", "go to berlin",
             "fly to trabzon", "fly to the city center", "fly to the next town"]
REJECT_TR = ["fotoğraf çek", "evin fotoğrafını çek", "iskeleye inince fotoğraf çek", "iskeleye inmeden fotoğraf çek",
             "paketi bırak", "o arabayı takip et", "istanbula uç", "kamerayı aç", "video çek", "tarlayı ilaçla",
             "binaya saldır", "havalimanının üstünden uç", "arabanın çatısına in", "pizzayı teslim et", "telefonumu bul",
             "takla at", "ağaca çarp", "hedefi vur", "şarkı söyle", "hava nasıl", "merhaba drone", "ankaraya dön",
             "bursaya uç", "antalyaya git", "parise uç", "konyaya git", "trabzona uç", "şehir merkezine uç"]


def reject_example(r, tr):
    """Unsupported action, possibly after normal steps, or a number far outside the safety limits."""
    k = r.random()
    if k < 0.35:  # out of range: too big or too high
        n = r.choice([60, 75, 80, 100, 120, 150, 200, 300, 500, 1000])
        if tr:
            t = r.choice([f"{n} metre kare çiz", f"{n} metre yüksekliğe kalk", f"{n} metre ileri git",
                          f"{n} metre yükseklikte 10 metre kare çiz", f"yarıçapı {n} metre olan bir daire çiz"])
        else:
            t = r.choice([f"fly a {n} meter square", f"take off to {n} meters", f"go forward {n} meters",
                          f"fly a 10 m square at {n} meters", f"fly a circle with radius {n} m"])
        return t
    t = r.choice(REJECT_TR if tr else REJECT_EN)
    if k < 0.65:  # a normal step first, then the impossible one: the whole command is refused
        first, _ = (tr_step if tr else en_step)(r.choice(["square", "forward", "takeoff", "circle"]), r)
        t = first + (r.choice([" sonra ", " ve ", ", "]) if tr else r.choice([" then ", " and ", ", "])) + t
    return t


def height_shape_example(r, tr):
    """A safe height plus one shape and no ending ("10 metre yükseklikte 20 metre kare çiz").

    Counter-examples for the refusal data: there a large number before "yükseklikte" means
    reject, so the model must also see many normal heights (up to 30 m) in the same sentence shape.
    """
    z = r.choice([z for z in ALTS if z >= 3])
    kind = r.choice(SHAPE_KINDS)
    t, d = (tr_step if tr else en_step)(kind, r)
    if tr:
        t = f"{tr_len(z, r)} yükseklikte {t}"
    else:
        t += r.choice([f" at {en_len(z, r)}", f" at {en_len(z, r)} height", f" at an altitude of {en_len(z, r)}"])
    return f"D:{t}", f"takeoff {fmt(z)};{d}"


def drone_example(r):
    tr = r.random() < 0.35
    k = r.random()
    if k < 0.08:
        return f"D:{reject_example(r, tr)}", "reject"
    if k < 0.10:
        return f"D:{r.choice(NEG_ONLY_TR if tr else NEG_ONLY_EN)}", "stay"
    if k < 0.11:
        return f"D:{r.choice(LAND_ONLY_TR if tr else LAND_ONLY_EN)}", "land"
    if k < 0.14:
        return height_shape_example(r, tr)
    negate = k < 0.18
    step = tr_step if tr else en_step
    n = r.choices([1, 2, 3], [0.4, 0.4, 0.2])[0]
    texts, dsl = [], []
    kinds = [r.choice([k for k in KINDS if k not in ("land", "takeoff")]) for _ in range(n)]
    if r.random() < 0.15:
        kinds = ["takeoff"] + kinds
    if not negate and r.random() < 0.45:
        kinds.append("land")
    for k in kinds:
        t, d = step(k, r)
        if k in SHAPE_KINDS and r.random() < 0.15:  # repeats
            times = r.choice([2, 3])
            if tr:
                t += r.choice([f" {times} kez", f" {times} defa", f" {tr_num(times, r)} kere"])
            else:
                t += r.choice([" twice" if times == 2 else " three times", f" {times} times"])
            d += f" x{times}"
        texts.append(t)
        dsl.append(d)
    # altitude modifier on the first movement ("at 1.5 meters")
    if kinds[0] != "takeoff" and r.random() < 0.35:
        z = r.choice(ALTS)
        if tr:
            texts[0] = f"{tr_len(z, r)} yükseklikte {texts[0]}"
        else:
            texts[0] += r.choice([f" at {en_len(z, r)}", f" at {en_len(z, r)} height",
                                  f" at an altitude of {en_len(z, r)}"])
        dsl = [f"takeoff {fmt(z)}"] + dsl
    joins = [" sonra ", " ve sonra ", " ardından ", ", sonra ", ", "] if tr else \
        [" then ", " and then ", ", then ", ", ", " after that ", " and "]
    text = texts[0]
    for t in texts[1:]:
        text += r.choice(joins) + t
    if r.random() < 0.2:
        text = (r.choice(["lütfen ", "drone ", "hadi "]) if tr else r.choice(["please ", "drone, ", "ok drone "])) + text
    if negate:
        text += r.choice(NEG_TR if tr else NEG_EN)
        dsl.append("stay")
    if r.random() < 0.1:
        text += " lütfen" if tr else " please"
    return f"D:{text}", ";".join(dsl)


# --------------------------------------------------------------------- sumo
STYLES = {
    "aggressive": ["be aggressive", "attack hard", "push him out", "go for the knockout", "fight hard",
                   "attack the opponent", "push the other robot", "agresif ol", "saldır", "rakibi it",
                   "sert oyna", "rakibe saldır", "rakibi ringden at",
                   "go for him", "attack now", "hit him", "push hard", "be offensive", "take him down",
                   "tackle him", "attack", "push", "saldırıya geç", "hücuma geç", "rakibi devir", "onu it",
                   "güçlü saldır", "rakibi yere düşür"],
    "defensive": ["be careful", "stay in the center", "play safe", "do not fall", "defend", "stay safe",
                  "dikkatli ol", "ortada kal", "güvenli oyna", "düşme", "savunma yap", "merkezde kal",
                  "be safe", "avoid risks", "stay in the middle", "keep your balance", "dont fall", "careful",
                  "protect your position", "no risks", "riske girme", "dengede kal", "merkezde dur",
                  "temkinli ol", "kendini savun", "risk alma ve düşme"],
    "explore": ["move around a lot", "cover the whole ring", "explore the ring", "win on coverage",
                "walk everywhere", "ringi gez", "çok hareket et", "her yeri dolaş", "ringin her yerine git",
                "go everywhere", "move a lot", "explore everything", "cover more area", "walk all around",
                "keep walking around", "her yere git", "ringi dolaş", "hareketli ol", "dur durak bilme"],
    "balanced": ["play normally", "balanced strategy", "normal mode", "just wrestle", "normal oyna",
                 "dengeli oyna", "normal mod", "regular play", "play standard", "just play", "default strategy",
                 "be balanced", "olağan oyna", "standart oyna", "sıradan oyna", "normal davran"],
}
SHORT = {"aggressive": "agg", "defensive": "def", "explore": "exp", "balanced": "bal"}


def coach_example(r):
    style = r.choice(list(STYLES))
    t = r.choice(STYLES[style])
    if r.random() < 0.25:  # two phrases with the same meaning ("be careful and do not fall")
        t += r.choice([" and ", " ve ", ", "]) + r.choice(STYLES[style])
    if r.random() < 0.3:
        t = r.choice(["please ", "robot, ", "ok ", "now ", "hadi ", "lütfen "]) + t
    if r.random() < 0.2:
        t += r.choice([" please", " now", " lütfen", "!"])
    return f"C:{t}", style


SUMO_FIELDS = {
    "sty": ["agg", "def", "exp", "bal"],
    "opp": ["left", "center", "right", "none"],
    "dist": ["near", "mid", "far"],
    "me": ["up", "fallen"],
    "edge": ["safe", "near"],
    "t": ["early", "mid", "late"],
}
SUMO_ACTIONS = ["get_up", "back_to_center", "push", "advance", "turn_left", "turn_right", "search", "explore"]


def sumo_teacher(s):
    """The rule policy that the LM learns to imitate (knowledge distillation)."""
    if s["me"] == "fallen":
        return "get_up"
    close_front = s["opp"] == "center" and s["dist"] == "near"
    if s["edge"] == "near":
        return "push" if (s["sty"] == "agg" and close_front) else "back_to_center"
    if s["opp"] == "none":
        if s["sty"] == "exp" or s["t"] == "late":
            return "explore"  # coverage decides the match on time-out
        return "search"
    if s["opp"] in ("left", "right"):
        if s["sty"] == "exp" and s["dist"] == "far":
            return "explore"
        return "turn_" + s["opp"]
    if close_front:
        return "push"
    if s["sty"] == "def" and s["dist"] == "far":
        return "search"
    if s["sty"] == "exp" and s["dist"] == "far":
        return "explore"
    return "advance"


def sumo_state_str(s):
    return " ".join(f"{k}={s[k]}" for k in SUMO_FIELDS)


def all_sumo_states():
    keys = list(SUMO_FIELDS)
    for vals in itertools.product(*SUMO_FIELDS.values()):
        yield dict(zip(keys, vals))


def sumo_example(r):
    if SUMO_LABELS and r.random() < 0.3:  # the few states learned from games: show them more often
        key = r.choice(sorted(SUMO_LABELS))
        return f"S:{key}", SUMO_LABELS[key]
    s = {k: r.choice(v) for k, v in SUMO_FIELDS.items()}
    return f"S:{sumo_state_str(s)}", sumo_label(s)


# --------------------------------------------------------------------- dataset
SUMO_LABELS = None  # optional {state string: action} learned from games (tinyllm/sumo_learn.py)


def sumo_label(s):
    key = sumo_state_str(s)
    return SUMO_LABELS.get(key, sumo_teacher(s)) if SUMO_LABELS else sumo_teacher(s)


def make_dataset(n, seed=0, mix=(0.75, 0.1, 0.15, 0.0)):
    from .maze import maze_example
    r = random.Random(seed)
    gens = [drone_example, coach_example, sumo_example, maze_example][:len(mix)]
    out = []
    for _ in range(n):
        g = r.choices(gens, mix)[0]
        x, y = g(r)
        out.append((x.lower().replace(">", " "), y))
    return out


def fmt_example(x, y=None):
    return f"{x}>" if y is None else f"{x}>{y}\n"

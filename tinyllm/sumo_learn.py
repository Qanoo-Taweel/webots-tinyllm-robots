"""Learn better sumo moves from real Webots games (not from the rule teacher).

    python -m tinyllm.sumo_learn eval/sumo_explore/* --out eval/sumo_learned_labels.json

Input: game folders written by scripts/run_sumo_league.py, played with exploration
(--epsilon > 0: some moves are random, so we also see what *other* actions do).

For every tiny-LM decision we measure what happened in the next few seconds, from the referee's
ground-truth positions (positions.csv; the robot itself never sees this file):
    +1.0  the opponent went down / out (its knock-out counter started)
    -1.0  we went down / out
    -0.5  we ended the window close to the ring border (|x| or |y| > 0.8 m)
    +0.5  we gained coverage (the tie-break rule of the competition), scaled per 0.5 m
Then, per situation (opponent direction, distance, fallen?, edge), we compare the average result of
each action. Where an action is clearly better than the teacher's choice (enough samples and a
margin), it becomes the new label. Everything else keeps the teacher's label.
The new labels are used for the aggressive and balanced styles (the competition setting);
"be careful" and "explore" coach styles keep the teacher, so the coach sentence still means what it says.
"""
import argparse
import csv
import glob
import gzip
import json
import os
from collections import defaultdict

from .data import SUMO_ACTIONS, all_sumo_states, sumo_state_str, sumo_teacher

KEY_FIELDS = ("opp", "dist", "me", "edge")
HORIZON = 3          # a decision is judged on its own window and the next two
MIN_SAMPLES = 6      # both the new action and the teacher's action need this many samples
MARGIN = 0.25        # the new action must beat the teacher's by this much plus one standard error


def load_positions(path):
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def window_reward(pos, t0, t1):
    w = [r for r in pos if t0 <= r["t"] <= t1]
    if len(w) < 2:
        return None
    a, b = w[0], w[-1]
    rew = 0.0
    if any(r["blue_ko"] > a["blue_ko"] for r in w):  # the opponent's knock-out count went up
        rew += 1.0
    if any(r["red_ko"] > a["red_ko"] for r in w):    # ours went up
        rew -= 1.0
    if max(abs(b["red_x"]), abs(b["red_y"])) > 0.8:
        rew -= 0.5
    span_a = max(abs(r["red_x"]) for r in pos if r["t"] <= t0) + max(abs(r["red_y"]) for r in pos if r["t"] <= t0)
    span_b = max(abs(r["red_x"]) for r in pos if r["t"] <= t1) + max(abs(r["red_y"]) for r in pos if r["t"] <= t1)
    rew += 0.5 * min(1.0, (span_b - span_a) / 0.5)
    return rew


def game_samples(folder):
    dec_path, pos_path = os.path.join(folder, "decisions.jsonl"), os.path.join(folder, "positions.csv")
    if not os.path.exists(pos_path):
        pos_path += ".gz"  # the copies kept in eval/sumo_explore/ are compressed
    if not (os.path.exists(dec_path) and os.path.exists(pos_path)):
        return []
    decisions = [json.loads(l) for l in open(dec_path) if l.strip()]
    pos = load_positions(pos_path)
    if not pos or not decisions:
        return []
    end = pos[-1]["t"]
    out = []
    for i, d in enumerate(decisions):
        rews = []
        for j in range(i, min(i + HORIZON, len(decisions))):
            t0 = decisions[j]["t"]
            t1 = decisions[j + 1]["t"] if j + 1 < len(decisions) else end
            r = window_reward(pos, t0, t1)
            if r is not None:
                rews.append(r * (0.7 ** (j - i)))
        if rews:
            out.append((tuple(d["state"][k] for k in KEY_FIELDS), d["action"], sum(rews)))
    return out


def _var(v):
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)


def learn(folders):
    stats = defaultdict(lambda: defaultdict(list))
    for f in folders:
        for key, action, r in game_samples(f):
            stats[key][action].append(r)
    changes = {}
    for key, by_action in stats.items():
        s = dict(zip(KEY_FIELDS, key), sty="agg", t="mid")
        teacher = sumo_teacher(s)
        if len(by_action.get(teacher, [])) < MIN_SAMPLES:
            continue
        t_mean = sum(by_action[teacher]) / len(by_action[teacher])
        best = max(((a, sum(v) / len(v)) for a, v in by_action.items() if len(v) >= MIN_SAMPLES and a in SUMO_ACTIONS),
                   key=lambda x: x[1])
        se = (_var(by_action[teacher]) / len(by_action[teacher]) + _var(by_action[best[0]]) / len(by_action[best[0]])) ** 0.5
        if best[0] != teacher and best[1] >= t_mean + MARGIN + se:
            changes[key] = {"teacher": teacher, "teacher_mean": round(t_mean, 3), "n_teacher": len(by_action[teacher]),
                            "standard_error": round(se, 3),
                            "new": best[0], "new_mean": round(best[1], 3), "n_new": len(by_action[best[0]])}
    labels = {}
    for s in all_sumo_states():
        key = tuple(s[k] for k in KEY_FIELDS)
        if key in changes and s["sty"] in ("agg", "bal") and s["me"] == "up":
            labels[sumo_state_str(s)] = changes[key]["new"]
    table = {"|".join(k): {a: {"n": len(v), "mean": round(sum(v) / len(v), 3)} for a, v in by.items()}
             for k, by in sorted(stats.items())}
    return labels, changes, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+", help="folders with game sub-folders (from run_sumo_league.py)")
    ap.add_argument("--out", default="eval/sumo_learned_labels.json")
    a = ap.parse_args()
    folders = [f for g in a.games for f in sorted(glob.glob(os.path.join(g, "*_*"))) if os.path.isdir(f)]
    labels, changes, table = learn(folders)
    with open(a.out, "w") as f:
        json.dump({"games": len(folders), "changed_situations": {"|".join(k): v for k, v in changes.items()},
                   "labels": labels, "action_values": table,
                   "how": __doc__.strip().splitlines()[0]}, f, indent=1)
    print(f"{len(folders)} games, {len(changes)} situations changed, {len(labels)} of 576 states relabelled")
    for k, v in changes.items():
        print(" ", k, v)


if __name__ == "__main__":
    main()

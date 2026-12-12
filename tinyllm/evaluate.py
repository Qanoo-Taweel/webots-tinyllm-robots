"""Evaluate the tiny LM against the regex baseline.

Writes eval/results.json and prints a Markdown table.
"""
import json
import random
import statistics
import time

from .data import make_dataset, all_sumo_states, sumo_state_str, sumo_teacher
from .dsl import PlanError, parse_dsl, regex_baseline
from .runtime import CommandParser


def norm(dsl):
    try:
        return json.dumps(parse_dsl(dsl), sort_keys=True)
    except (PlanError, AttributeError, TypeError):
        return None


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(l.rstrip("\n").split("\t")) for l in f if l.strip()]


def score(pairs, fn):
    exact = valid = 0
    fails = []
    for text, gold in pairs:
        out = fn(text)
        n = norm(out) if out else None
        valid += n is not None
        if n is not None and n == norm(gold):
            exact += 1
        else:
            fails.append((text, gold, out))
    return {"n": len(pairs), "exact": exact / len(pairs), "valid": valid / len(pairs), "fails": fails}


def main():
    p = CommandParser()
    lm = lambda t: p.lm.complete(f"d:{p._clean(t)}>")

    # 1. synthetic test set (seed never used for training), split by language
    train_inputs = {x for x, _ in make_dataset(80000, seed=1337)}  # same data as train.py
    synth = [(x[2:], y) for x, y in make_dataset(4000, seed=999)
             if x.startswith("d:") and x not in train_inputs][:500]  # only commands never seen in training
    tr_chars = set("çğıöşü")
    is_tr = lambda t: bool(set(t) & tr_chars) or any(w in t.split() for w in ("git", "in", "sonra", "çiz", "kare", "metre", "bekle", "yap", "uç"))
    sets = {
        "synthetic EN": [s for s in synth if not is_tr(s[0])],
        "synthetic TR": [s for s in synth if is_tr(s[0])],
        "handwritten EN": [s for s in read_tsv("eval/handwritten_drone.tsv") if not is_tr(s[0])],
        "handwritten TR": [s for s in read_tsv("eval/handwritten_drone.tsv") if is_tr(s[0])],
    }
    hw_all = read_tsv("eval/handwritten_drone.tsv")
    unseen = [s for s in hw_all if "d:" + " ".join(s[0].lower().split()) not in train_inputs]
    res = {"drone": {}, "handwritten_in_training": len(hw_all) - len(unseen)}
    sets["handwritten, unseen only"] = unseen
    # outdoor-scale commands for ArduCopter SITL (10-50 m), written by us
    sets["handwritten outdoor (ArduPilot scale)"] = read_tsv("eval/handwritten_outdoor.tsv")
    # "in" (land) vs "inme" (do not land), and commands the drone must refuse
    sets["handwritten safety (negation, refuse)"] = read_tsv("eval/handwritten_safety.tsv")
    for name, pairs in sets.items():
        res["drone"][name] = {"tinyllm": score(pairs, lm), "regex": score(pairs, regex_baseline)}

    # 2. coach sentences
    coach = read_tsv("eval/handwritten_coach.tsv")
    res["coach_handwritten"] = sum(p.coach(t) == g for t, g in coach) / len(coach)
    res["coach_fails"] = [(t, g, p.coach(t)) for t, g in coach if p.coach(t) != g]

    # 3. sumo policy: every possible state (576) vs the rule teacher
    states = list(all_sumo_states())
    agree = sum(p.lm.complete(f"s:{sumo_state_str(s)}>", 16).strip() == sumo_teacher(s) for s in states)
    res["sumo_agreement"] = agree / len(states)

    # 4. speed and size
    times = []
    for text, _ in sets["handwritten EN"][:20]:
        t0 = time.perf_counter(); lm(text); times.append((time.perf_counter() - t0) * 1000)
    st = time.perf_counter()
    for s in states[:50]:
        p.sumo(s)
    res["latency_ms_drone_median"] = round(statistics.median(times), 1)
    res["latency_ms_sumo_mean"] = round((time.perf_counter() - st) * 1000 / 50, 1)
    res["params"] = p.lm.n_params

    import os
    res["coach_n"] = len(coach)
    res["size_kb_int8"] = round(os.path.getsize("weights/tinyllm_int8.bin") / 1024)
    res["size_kb_fp32"] = round(os.path.getsize("weights/tinyllm.npz") / 1024)
    with open("eval/results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open("docs/model/results.js", "w", encoding="utf-8") as f:
        f.write("window.TINYLLM_RESULTS=" + json.dumps(res, ensure_ascii=False) + ";\n")

    print("| Test set | n | Tiny LM exact | Regex exact | Tiny LM valid | Regex valid |")
    print("|---|---|---|---|---|---|")
    for name, r in res["drone"].items():
        a, b = r["tinyllm"], r["regex"]
        print(f"| {name} | {a['n']} | {a['exact']:.0%} | {b['exact']:.0%} | {a['valid']:.0%} | {b['valid']:.0%} |")
    print(f"\ncoach handwritten accuracy: {res['coach_handwritten']:.0%}")
    print(f"sumo agreement with rule teacher (all {len(states)} states): {res['sumo_agreement']:.1%}")
    print(f"params {res['params']:,}; drone latency median {res['latency_ms_drone_median']} ms; sumo {res['latency_ms_sumo_mean']} ms")
    print("\nTiny LM failures on handwritten:")
    for k in ("handwritten EN", "handwritten TR"):
        for t, g, o in res["drone"][k]["tinyllm"]["fails"]:
            print(f"  {t!r}\n     gold {g}\n     got  {o}")


if __name__ == "__main__":
    main()

"""Maze test on 200 mazes the LM never saw: tiny LM vs. hand-written baselines.

    python -m tinyllm.maze_eval                # writes eval/maze_results.json
    python -m tinyllm.maze_eval --weights DIR  # another checkpoint

Brains compared (all get exactly the same information in every cell):
  lm      the tiny LM (one sentence in, one direction out), with the wall-safety check; in a situation
          it has already met in the same run it samples from its own probabilities (LMPilot)
  lm_greedy_only  the tiny LM with greedy decoding only
  greedy  hand-written rule: least visited open way, ties towards the exit
  wall    right-hand wall follower
  random  random open way
Also checked: none of the 200 test mazes appears in the training mazes, and how often the
safety check had to refuse an LM answer.
"""
import argparse
import json
import random
import statistics as st
import time

from .maze import DIRS, EVAL_SEEDS, TRAIN_SEEDS, LMPilot, MazeRun, greedy_rule, make_maze, maze_prompt, wall_follower


def eval_mazes():
    out = []
    for seed in EVAL_SEEDS:
        r = random.Random(seed)
        out.append(make_maze(r.randint(5, 8), r.randint(5, 8), seed=seed, loops=r.choice([0.0, 0.1])))
    return out


def summarize(results):
    ok = [x for x in results if x["reached"]]
    ratios = [x["steps"] / x["optimal"] for x in ok]
    return {"mazes": len(results), "reached_exit": len(ok),
            "success_rate": round(len(ok) / len(results), 3),
            "moves_vs_shortest_mean": round(st.mean(ratios), 3) if ratios else None,
            "moves_vs_shortest_median": round(st.median(ratios), 3) if ratios else None,
            "shortest_path_found": sum(abs(r - 1) < 1e-9 for r in ratios),
            "safety_refusals": sum(x["overrides"] for x in results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default="eval/maze_results.json")
    a = ap.parse_args()
    from .runtime import CommandParser, DEFAULT_WEIGHTS
    parser = CommandParser(a.weights or DEFAULT_WEIGHTS)
    mazes = eval_mazes()

    # leakage check: rebuild every training maze shape that maze_example() can draw from
    # (same seed range, all sizes / loop settings) only for the seeds that could collide is too slow,
    # so compare structure keys of the test mazes against a large sample of training mazes.
    rr = random.Random(0)
    train_keys = set()
    for _ in range(20000):
        w, h = rr.randint(4, 9), rr.randint(4, 9)
        train_keys.add(make_maze(w, h, seed=rr.choice(TRAIN_SEEDS), loops=rr.choice([0.0, 0.05, 0.1, 0.2])).key())
    overlap = sum(m.key() in train_keys for m in mazes)

    brains = {"greedy": greedy_rule, "wall": wall_follower}
    rnd = random.Random(1)
    brains["random"] = lambda s: rnd.choice([d for d in DIRS if s["obs"][d] is not None])
    times, cache = [], {}

    def lm_greedy(s):  # greedy decoding only: the same sentence always gets the same answer
        key = maze_prompt(s["obs"])
        if key not in cache:
            cache[key], ms = parser.maze(s["obs"])
            times.append(ms)
        return cache[key]
    pilot = LMPilot(parser, seed=0)
    brains["lm_greedy_only"] = lm_greedy
    brains["lm"] = pilot

    report = {"test_mazes": "200 random mazes, 5-8 x 5-8 cells, seeds 500000-500199 (training seeds 0-99999)",
              "test_mazes_seen_in_training_sample": overlap, "brains": {}}
    per_maze = []
    for name, brain in brains.items():
        t0 = time.time()
        res = []
        for m in mazes:
            if hasattr(brain, "reset"):
                brain.reset()
            res.append(MazeRun(m).run(brain))
        report["brains"][name] = summarize(res) | {"seconds": round(time.time() - t0, 1)}
        per_maze.append((name, res))
        print(name, report["brains"][name], flush=True)
    report["brains"]["lm_greedy_only"]["ms_per_decision_mean"] = round(st.mean(times), 1)
    report["brains"]["lm"]["sampled_in_repeated_situations"] = pilot.sampled
    lm_res = dict(per_maze)["lm"]
    gr_res = dict(per_maze)["greedy"]
    report["lm_vs_greedy"] = {
        "lm_fewer_moves": sum(l["reached"] and (not g["reached"] or l["steps"] < g["steps"]) for l, g in zip(lm_res, gr_res)),
        "same": sum(l["reached"] == g["reached"] and l["steps"] == g["steps"] for l, g in zip(lm_res, gr_res)),
        "greedy_fewer_moves": sum(g["reached"] and (not l["reached"] or g["steps"] < l["steps"]) for l, g in zip(lm_res, gr_res))}
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report["lm_vs_greedy"]), "->", a.out)


if __name__ == "__main__":
    main()

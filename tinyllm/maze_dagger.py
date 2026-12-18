"""DAgger for the maze task: let the current tiny LM fly training mazes, keep every situation it
reached, and label each one with the oracle (shortest way out). Training on these teaches the LM
how to get out of the loops and dead ends that *it* runs into.

    python -m tinyllm.maze_dagger --weights weights --mazes 400 --out weights/maze_dagger.jsonl
"""
import argparse
import json
import random

from .maze import TRAIN_SEEDS, MazeRun, make_maze, maze_prompt, oracle_move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--mazes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from .runtime import CommandParser, DEFAULT_WEIGHTS
    parser = CommandParser(a.weights or DEFAULT_WEIGHTS)
    r = random.Random(a.seed)
    cache, rows, solved = {}, {}, 0
    for i in range(a.mazes):
        w, h = r.randint(4, 9), r.randint(4, 9)
        maze = make_maze(w, h, seed=r.choice(TRAIN_SEEDS), loops=r.choice([0.0, 0.05, 0.1, 0.2]))
        dist = maze.distances()
        run = MazeRun(maze, max_steps=3 * w * h)

        def brain(st):
            p = maze_prompt(st["obs"])
            rows[p] = oracle_move(maze, run.cell, dist)  # label: what the oracle would do here
            if p not in cache:
                cache[p] = parser.maze(st["obs"])[0]
            return cache[p]
        solved += run.run(brain)["reached"]
        if (i + 1) % 50 == 0:
            print(f"{i + 1} mazes, solved {solved}, {len(rows)} situations", flush=True)
    with open(a.out, "w") as f:
        for p, y in rows.items():
            f.write(json.dumps({"prompt": p, "answer": y}) + "\n")
    print(f"solved {solved}/{a.mazes}; wrote {len(rows)} labelled situations to {a.out}")


if __name__ == "__main__":
    main()

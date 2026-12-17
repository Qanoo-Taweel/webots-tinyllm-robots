"""Draw a maze flight: walls, start, exit and the path the drone really flew in SITL.

    python ardupilot/plot_maze.py maze_logs/maze2_lm_01.json            # -> maze_logs/maze2_lm_01.png
    python ardupilot/plot_maze.py eval/maze_sitl/maze*_lm_01.json --out docs/img/maze_flights.png
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from maze_flight import ALT, CELL, test_maze, to_metres, wall_segments_m  # noqa: E402


def draw(ax, result_path):
    res = json.load(open(result_path))
    maze = test_maze(res["maze"])
    for (n0, e0), (n1, e1) in wall_segments_m(maze):
        ax.plot([e0, e1], [n0, n1], color="#333", lw=2.5, solid_capstyle="round")
    csv_path = result_path[:-5] + ".csv"
    if os.path.exists(csv_path):
        rows = [r for r in csv.DictReader(open(csv_path)) if float(r["alt"]) > 0.5 * ALT]
        if rows:
            # the log is in the simulator's frame; the first take-off point is the start cell centre
            first = next(csv.DictReader(open(csv_path)))
            n0, e0 = float(first["north"]), float(first["east"])
            ax.plot([float(r["east"]) - e0 for r in rows], [float(r["north"]) - n0 for r in rows],
                    color="#1f77b4", lw=1.6, label="flown in SITL")
    sn, se = to_metres(maze, maze.start)
    gn, ge = to_metres(maze, maze.goal)
    ax.scatter([se], [sn], s=90, color="#2ca02c", zorder=5, label="start")
    ax.scatter([ge], [gn], s=110, marker="*", color="#d62728", zorder=5, label="exit")
    ax.set_aspect("equal")
    ax.set_title(f"maze {res['maze']} ({maze.w}x{maze.h}): {res['moves']} moves "
                 f"(shortest {res['shortest']}), {'exit reached' if res['reached_exit'] else 'NOT reached'}", fontsize=9)
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.margins(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, len(a.results), figsize=(4.6 * len(a.results), 4.8), squeeze=False)
    for ax, r in zip(axes[0], a.results):
        draw(ax, r)
    axes[0][0].legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    out = a.out or a.results[0][:-5] + ".png"
    fig.savefig(out, dpi=130)
    print("saved", out, f"(cell = {CELL:g} m)")


if __name__ == "__main__":
    main()

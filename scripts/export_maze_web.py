"""Write docs/model/maze.js (website) from eval/maze_results.json and eval/maze_sitl/*.json."""
import glob
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
off = json.load(open(os.path.join(ROOT, "eval", "maze_results.json")))
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "eval", "maze_sitl", "maze*_lm_*.json")))]
lm = off["brains"]["lm"]
tiles = [[f"{lm['reached_exit']}/{lm['mazes']}", "unseen mazes solved by the tiny LM"],
         [f"{lm['moves_vs_shortest_median']}x", "median moves / shortest path"]]
if runs:
    ok = sum(r["reached_exit"] for r in runs)
    tiles.append([f"{ok}/{len(runs)}", "SITL flights reached the exit"])
    tiles.append([f"{min(r['min_wall_clearance_m'] for r in runs if r['min_wall_clearance_m'] is not None):.1f} m",
                  "closest the drone came to a wall"])
data = {"offline": off, "tiles": tiles, "sitl_figure": bool(runs),
        "sitl": [{k: r[k] for k in ("maze", "run", "reached_exit", "moves", "shortest", "flight_seconds",
                                    "min_wall_clearance_m", "refused_by_safety_check")} for r in runs]}
with open(os.path.join(ROOT, "docs", "model", "maze.js"), "w") as f:
    f.write("window.TINYLLM_MAZE=" + json.dumps(data) + ";\n")
print("wrote docs/model/maze.js", tiles)
if runs:
    for m in sorted({r["maze"] for r in runs}):
        rr = [r for r in runs if r["maze"] == m]
        secs = [r["flight_seconds"] for r in rr if r["flight_seconds"]]
        print(f"maze {m}: {sum(r['reached_exit'] for r in rr)}/{len(rr)} exit, moves {rr[0]['moves']}, "
              f"time {st.mean(secs):.0f}±{st.pstdev(secs):.0f} s")

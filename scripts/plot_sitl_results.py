"""Six SITL flights from eval/sitl_results.json in one figure (website + report)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ardupilot"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_flight import load, planned_path

r = json.load(open("eval/sitl_results.json", encoding="utf-8"))["results"]
fig, axes = plt.subplots(2, 3, figsize=(12, 8.2))
for ax, i in zip(axes.flat, [0, 5, 2, 3, 4, 9]):
    x = r[i]
    rows = load(x["log"])
    plan = planned_path(rows)
    ax.plot([p[1] for p in plan], [p[0] for p in plan], "o--", ms=3, color="#888888", label="planned by the tiny LM")
    ax.plot([q["east"] for q in rows], [q["north"] for q in rows], color="#1f6feb", lw=1.8, label="flown in ArduCopter SITL")
    ax.plot([0], [0], "o", color="#ff5a1f", ms=7, label="take-off point")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.3)
    c = x["command"] if len(x["command"]) < 48 else x["command"][:46] + "…"
    ax.set_title(f'"{c}"\n{x["tiny_lm"]}  |  mean error {x["path_error_mean_m"]} m', fontsize=9)
    ax.set_xlabel("east (m)", fontsize=8)
    ax.set_ylabel("north (m)", fontsize=8)
    ax.tick_params(labelsize=8)
axes[0][0].legend(fontsize=8, loc="center")
plt.tight_layout()
plt.savefig("docs/img/sitl_paths.png", dpi=130)
plt.savefig("report/sitl_paths.png", dpi=160)
print("saved docs/img/sitl_paths.png and report/sitl_paths.png")

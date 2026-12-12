"""Figures for the report: pipeline diagram, planned paths from real model outputs, training loss."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from tinyllm.dsl import to_waypoints
from tinyllm.runtime import CommandParser

OR, BL, INK = "#ff5a1f", "#0b4f8a", "#10131a"
os.makedirs("report", exist_ok=True)

# 1. pipeline
fig, ax = plt.subplots(figsize=(10, 2.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
boxes = [("Sentence", '"fly a 20 m square\nat 10 m,\nthen land"', BL),
         ("Tiny LM", "stories260K\nshape, 230K\nparameters", OR),
         ("Command text", "takeoff 10;\nsquare 20;land", BL),
         ("Validator", "grammar and\nlimits ->\nJSON plan", BL),
         ("Robot", "kontrol.py\ngoto() calls\n(ArduCopter SITL)", BL)]
for i, (t, s, c) in enumerate(boxes):
    x = 0.15 + i * 2
    ax.add_patch(FancyBboxPatch((x, 0.45), 1.6, 1.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=c if c == OR else "white", ec=c, lw=2))
    col = "white" if c == OR else INK
    ax.text(x + 0.8, 1.68, t, ha="center", va="center", fontsize=12, weight="bold", color=col)
    ax.text(x + 0.8, 1.0, s, ha="center", va="center", fontsize=7.5, color=col, family="monospace")
    if i < 4:
        ax.annotate("", xy=(x + 2.0, 1.25), xytext=(x + 1.65, 1.25), arrowprops=dict(arrowstyle="->", lw=2, color=OR))
ax.text(5, 0.12, "Sumo uses the same model: state text -> action (push, turn_left, get_up ...)", ha="center", fontsize=9.5, color="#4a5368")
plt.savefig("report/pipeline.png", dpi=200, bbox_inches="tight"); plt.close()

# 2. planned paths from real model outputs
p = CommandParser()
cmds = ["fly a 2 meter square at 1.5 meters then land", "draw a circle of radius 1.5 m",
        "go forward 3 meters then go left 2 meters then land", "1,5 metre yükseklikte 3 x 2 dikdörtgen çiz"]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6))
for ax, c in zip(axs, cmds):
    r = p.drone(c)
    w = to_waypoints(r["actions"])
    left, fwd = [q[1] for q in w], [q[0] for q in w]
    ax.plot(left, fwd, color=OR, lw=2.5); ax.plot(0, 0, "o", color=BL)
    ax.invert_xaxis(); ax.set_xlabel("left (m)", fontsize=8); ax.set_ylabel("forward (m)", fontsize=8)
    ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_title(f'"{c}"\n-> {r["dsl"]}', fontsize=8)
    ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig("report/plans.png", dpi=200); plt.close()

# 3. training loss
log = json.load(open("weights/train_log.json"))
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.plot([e["step"] for e in log["log"]], [e["loss"] for e in log["log"]], color=BL)
ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("report/loss.png", dpi=200); plt.close()
print("figures written to report/")

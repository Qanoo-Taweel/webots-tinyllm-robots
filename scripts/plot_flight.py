"""Plot the planned path vs the flown path from webots/flight_log.csv and print the tracking error."""
import csv
import math
import sys

import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "webots/flight_log.csv"
rows = [list(map(float, r[:7])) for r in list(csv.reader(open(path)))[1:]]
t, x, y, z, wx, wy, wz = zip(*rows)
err = [math.hypot(a - c, b - d) for a, b, c, d in zip(x, y, wx, wy)]
print(f"duration {t[-1]:.1f} s, mean distance to current waypoint {sum(err) / len(err):.2f} m, max {max(err):.2f} m")
fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
ax[0].plot(wx, wy, "--", label="planned (from tiny LM)")
ax[0].plot(x, y, label="flown (Webots)")
ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Top view"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
ax[1].plot(t, z, label="altitude"); ax[1].plot(t, wz, "--", label="target"); ax[1].legend(); ax[1].set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("flight_plot.png", dpi=150); print("saved flight_plot.png")

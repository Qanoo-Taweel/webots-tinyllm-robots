"""Planned path vs flown path for one or more flight logs from llm_flight.py.

    python ardupilot/plot_flight.py flight_log.csv            -> flight_plot.png
    python ardupilot/plot_flight.py a.csv b.csv --out all.png
"""
import argparse
import csv
import math


def load(path, relative=True):
    """Rows of a flight log, from the first step on. With relative=True, positions are
    shifted so that the take-off point is (0, 0)."""
    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    rows = [r for r in rows if r["step"] >= 1]
    if relative and rows:
        n0, e0 = rows[0]["target_north"], rows[0]["target_east"]
        for r in rows:
            for a, b in (("north", n0), ("target_north", n0), ("east", e0), ("target_east", e0)):
                r[a] = r[a] - b
    return rows


def _seg_dist(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def planned_path(rows):
    """The ordered list of horizontal targets the drone was sent to."""
    pts = []
    for r in rows:
        p = (r["target_north"], r["target_east"])
        if not pts or p != pts[-1]:
            pts.append(p)
    return pts


def path_error(rows, min_alt=1.0):
    """Horizontal distance (m) from each airborne position to the leg it is flying
    (from the previous target to the current one): returns (mean, max)."""
    errs, prev, cur = [], None, None
    for r in rows:
        t = (r["target_north"], r["target_east"])
        if t != cur:
            prev, cur = cur if cur is not None else t, t
        if r["alt"] > min_alt:
            errs.append(_seg_dist((r["north"], r["east"]), prev, cur))
    if not errs:
        return 0.0, 0.0
    return sum(errs) / len(errs), max(errs)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*", default=["flight_log.csv"])
    ap.add_argument("--titles", nargs="*")
    ap.add_argument("--out", default="flight_plot.png")
    a = ap.parse_args()
    n = len(a.logs)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), squeeze=False)
    for i, (path, ax) in enumerate(zip(a.logs, axes[0])):
        rows = load(path)
        plan = planned_path(rows)
        mean_e, max_e = path_error(rows)
        print(f"{path}: {rows[-1]['t']:.0f} s, path error mean {mean_e:.2f} m, max {max_e:.2f} m")
        # plot east on x and north on y, like a map
        ax.plot([p[1] for p in plan], [p[0] for p in plan], "o--", ms=3, color="#888888", label="planned (tiny LM)")
        ax.plot([r["east"] for r in rows], [r["north"] for r in rows], color="#1f6feb", lw=1.8, label="flown (ArduCopter SITL)")
        ax.set_aspect("equal", adjustable="datalim")
        title = a.titles[i] if a.titles and i < len(a.titles) else path
        ax.set_title(f"{title}\nmean error {mean_e:.2f} m, max {max_e:.2f} m", fontsize=9)
        ax.set_xlabel("east (m)")
        ax.set_ylabel("north (m)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()

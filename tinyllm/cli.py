"""Try the model from the terminal.

  python -m tinyllm.cli "fly a 2 meter square at 1.5 meters then land"
  python -m tinyllm.cli --coach "be aggressive"
  python -m tinyllm.cli            # interactive
"""
import json
import sys

from .dsl import to_waypoints
from .runtime import CommandParser


def show(p, text):
    r = p.drone(text)
    print(f"  tiny LM : {r['dsl']}   ({r['source']}, {r['ms']} ms)")
    print(f"  JSON    : {json.dumps({'actions': r['actions']})}")
    print(f"  path    : {len(to_waypoints(r['actions']))} waypoints")


def main():
    p = CommandParser()
    args = sys.argv[1:]
    if args[:1] == ["--coach"]:
        print(p.coach(" ".join(args[1:])))
    elif args:
        show(p, " ".join(args))
    else:
        print(f"tiny LM with {p.lm.n_params:,} parameters. Type a drone command (empty line to quit).")
        while (t := input("> ").strip()):
            show(p, t)


if __name__ == "__main__":
    main()

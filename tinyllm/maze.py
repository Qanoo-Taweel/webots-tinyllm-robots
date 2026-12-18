"""Maze task for the drone: the tiny LM chooses the next move in every cell.

The drone flies through a maze it has never seen. It knows only
  * what its four range sensors say right now (wall or open, per direction),
  * how often it has already been in each neighbouring cell (its own memory),
  * where the exit is relative to itself (like a GPS waypoint), in cells.
It does NOT know the walls of the maze.

Each step this becomes one short sentence for the tiny LM, for example

    north open, east wall, south visited, west visited twice. goal 2 north 3 west

and the LM answers one word: north, east, south or west.

Training labels come from an oracle that sees the whole maze (shortest path to the exit),
on states reached by a mix of oracle and random moves. So the LM is not given a rule: it has to
learn from examples how to use partial information. A safety check outside the LM only refuses a
move into a wall (see `MazeRun.step`).
"""
import random
from collections import deque

DIRS = ["north", "east", "south", "west"]
DELTA = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}  # (east, north) in cells
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


class Maze:
    """width x height cells; cell (x, y): x grows to the east, y to the north."""

    def __init__(self, width, height, passages, goal, start=(0, 0)):
        self.w, self.h = width, height
        self.passages = passages  # set of frozenset({cell_a, cell_b})
        self.goal, self.start = goal, start

    def inside(self, c):
        return 0 <= c[0] < self.w and 0 <= c[1] < self.h

    def is_open(self, c, d):
        n = (c[0] + DELTA[d][0], c[1] + DELTA[d][1])
        return self.inside(n) and frozenset((c, n)) in self.passages

    def neighbour(self, c, d):
        return (c[0] + DELTA[d][0], c[1] + DELTA[d][1])

    def distances(self, target=None):
        """BFS distance (in moves) from every cell to target (default: the goal)."""
        target = self.goal if target is None else target
        dist = {target: 0}
        q = deque([target])
        while q:
            c = q.popleft()
            for d in DIRS:
                if self.is_open(c, d):
                    n = self.neighbour(c, d)
                    if n not in dist:
                        dist[n] = dist[c] + 1
                        q.append(n)
        return dist

    def walls(self):
        """Wall segments as ((x0, y0), (x1, y1)) in cell units; cell (x, y) spans x-0.5..x+0.5."""
        segs = []
        for x in range(self.w):
            for y in range(self.h):
                c = (x, y)
                if not self.is_open(c, "north"):
                    segs.append(((x - 0.5, y + 0.5), (x + 0.5, y + 0.5)))
                if not self.is_open(c, "east"):
                    segs.append(((x + 0.5, y - 0.5), (x + 0.5, y + 0.5)))
                if y == 0:
                    segs.append(((x - 0.5, -0.5), (x + 0.5, -0.5)))
                if x == 0:
                    segs.append(((-0.5, y - 0.5), (-0.5, y + 0.5)))
        return segs

    def key(self):
        return (self.w, self.h, self.start, self.goal, tuple(sorted(tuple(sorted(p)) for p in self.passages)))

    def ascii(self, path=()):
        path = set(path)
        rows = ["+" + "---+" * self.w]
        for y in reversed(range(self.h)):
            line, under = "|", "+"
            for x in range(self.w):
                c = (x, y)
                mark = "G" if c == self.goal else "S" if c == self.start else "*" if c in path else " "
                line += f" {mark} " + (" " if self.is_open(c, "east") else "|")
                under += ("   " if self.is_open(c, "south") else "---") + "+"
            rows += [line, under]
        return "\n".join(rows)


def make_maze(width, height, seed, loops=0.1, goal=None, start=None):
    """Random maze (depth-first carving) with a few extra openings (loops).

    Start and goal are random cells at least half the maze apart, so the exit can be in any
    direction (not always the same corner)."""
    r = random.Random(seed)
    seen, stack, passages = {(0, 0)}, [(0, 0)], set()
    while stack:
        c = stack[-1]
        options = [c2 for d in DIRS for c2 in [(c[0] + DELTA[d][0], c[1] + DELTA[d][1])]
                   if 0 <= c2[0] < width and 0 <= c2[1] < height and c2 not in seen]
        if not options:
            stack.pop()
            continue
        n = r.choice(options)
        passages.add(frozenset((c, n)))
        seen.add(n)
        stack.append(n)
    for x in range(width):  # remove a few extra walls so there is more than one way
        for y in range(height):
            for d in ("north", "east"):
                n = (x + DELTA[d][0], y + DELTA[d][1])
                if n[0] < width and n[1] < height and r.random() < loops:
                    passages.add(frozenset(((x, y), n)))
    cells = [(x, y) for x in range(width) for y in range(height)]
    if start is None:
        start = r.choice(cells)
    if goal is None:
        far = [c for c in cells if abs(c[0] - start[0]) + abs(c[1] - start[1]) >= (width + height) // 2]
        goal = r.choice(far or [c for c in cells if c != start])
    return Maze(width, height, passages, goal, start)


# --------------------------------------------------------------------- the LM's view
def visit_word(n):
    """0 -> open, 1 -> visited, 2..9 -> visited N times (the drone's own memory of that cell)."""
    return "open" if n == 0 else "visited" if n == 1 else f"visited {min(n, 9)} times"


def goal_words(dx, dy):
    if dx == 0 and dy == 0:
        return "goal here"
    parts = []
    if dy:
        parts.append(f"{abs(dy)} {'north' if dy > 0 else 'south'}")
    if dx:
        parts.append(f"{abs(dx)} {'east' if dx > 0 else 'west'}")
    return "goal " + " ".join(parts)


def observation(maze, cell, visits, sensed=None):
    """What the drone knows in `cell`. sensed: {dir: True if open} (from range sensors in flight);
    default: read it from the maze (offline simulation)."""
    obs = {}
    for d in DIRS:
        is_open = sensed[d] if sensed is not None else maze.is_open(cell, d)
        obs[d] = visits.get(maze.neighbour(cell, d), 0) if is_open else None  # None = wall
    obs["dx"], obs["dy"] = maze.goal[0] - cell[0], maze.goal[1] - cell[1]
    return obs


def maze_prompt(obs):
    walls = ", ".join(f"{d} {'wall' if obs[d] is None else visit_word(obs[d])}" for d in DIRS)
    return f"{walls}. {goal_words(obs['dx'], obs['dy'])}"


# --------------------------------------------------------------------- policies
def oracle_move(maze, cell, dist=None):
    """Teacher: the first move of a shortest path (sees the whole maze; used only for labels)."""
    dist = dist or maze.distances()
    options = [d for d in DIRS if maze.is_open(cell, d)]
    return min(options, key=lambda d: dist.get(maze.neighbour(cell, d), 10 ** 6))


def wall_follower(state):
    """Baseline: right-hand rule. state needs 'heading' and obs."""
    obs, h = state["obs"], state["heading"]
    i = DIRS.index(h)
    for turn in (1, 0, -1, 2):  # right, straight, left, back
        d = DIRS[(i + turn) % 4]
        if obs[d] is not None:
            return d
    return OPPOSITE[h]


def greedy_rule(state):
    """Baseline written by hand: least visited open neighbour, ties broken towards the goal."""
    obs = state["obs"]
    dx, dy = obs["dx"], obs["dy"]

    def score(d):
        ex, ey = DELTA[d]
        return (obs[d], -(ex * dx + ey * dy))
    return min((d for d in DIRS if obs[d] is not None), key=score)


class LMPilot:
    """The tiny LM as the maze brain.

    Normally it takes the LM's answer (greedy decoding). If the drone is in *exactly the same
    situation* again (same sentence as earlier in this flight), greedy decoding would give the same
    answer and the drone could circle forever. Then the direction is drawn at random using the LM's
    own probabilities for north / east / south / west (like sampling with temperature 1 in a chatbot).
    The choice is still the LM's; nothing here knows the maze.
    """

    def __init__(self, parser, seed=0):
        self.parser, self.rng = parser, random.Random(seed)
        self.cache, self.seen, self.timing = {}, set(), []
        self.sampled = 0

    def reset(self):
        self.seen = set()

    def __call__(self, state):
        import time
        prompt = maze_prompt(state["obs"])
        t0 = time.perf_counter()
        if prompt not in self.cache:
            self.cache[prompt] = (self.parser.maze(state["obs"])[0], self.parser.maze_probs(state["obs"]))
        answer, probs = self.cache[prompt]
        if prompt in self.seen:
            self.sampled += 1
            answer = self.rng.choices(list(probs), weights=list(probs.values()))[0]
        self.seen.add(prompt)
        self.timing.append((time.perf_counter() - t0) * 1000)
        return answer


class MazeRun:
    """One trip through a maze. `choose(state) -> direction` is the brain (the LM or a baseline).

    The only rule outside the brain is safety: a move into a wall (or an answer that is not a
    direction) is refused and replaced by the least visited open direction. Every refusal is counted.
    """

    def __init__(self, maze, max_steps=None):
        self.maze = maze
        self.cell, self.heading = maze.start, "north"
        self.visits = {maze.start: 1}
        self.path = [maze.start]
        self.max_steps = max_steps or 4 * maze.w * maze.h
        self.overrides = 0
        self.decisions = []

    def state(self, sensed=None):
        return {"obs": observation(self.maze, self.cell, self.visits, sensed), "heading": self.heading}

    def step(self, choose, sensed=None):
        st = self.state(sensed)
        d = choose(st)
        safe = d in DIRS and st["obs"][d] is not None
        if not safe:
            self.overrides += 1
            d = min((x for x in DIRS if st["obs"][x] is not None), key=lambda x: st["obs"][x])
        self.decisions.append({"cell": self.cell, "prompt": maze_prompt(st["obs"]), "answer": d, "safe": safe})
        self.cell = self.maze.neighbour(self.cell, d)
        self.heading = d
        self.visits[self.cell] = self.visits.get(self.cell, 0) + 1
        self.path.append(self.cell)
        return d

    def run(self, choose):
        while self.cell != self.maze.goal and len(self.path) <= self.max_steps:
            self.step(choose)
        return {"reached": self.cell == self.maze.goal, "steps": len(self.path) - 1,
                "optimal": self.maze.distances()[self.maze.start], "overrides": self.overrides}


# --------------------------------------------------------------------- training data
TRAIN_SEEDS = range(0, 100000)          # mazes for training data
EVAL_SEEDS = range(500000, 500200)      # unseen mazes for evaluation (checked: no overlap)


def goal_seeker(r):
    """A naive brain that walks towards the exit and ignores its memory. It gets stuck in loops,
    which is exactly the kind of situation the LM must learn to get out of."""
    def choose(st):
        obs, dx, dy = st["obs"], st["obs"]["dx"], st["obs"]["dy"]
        opts = [d for d in DIRS if obs[d] is not None]
        good = [d for d in opts if DELTA[d][0] * dx + DELTA[d][1] * dy > 0]
        return r.choice(good or opts)
    return choose


EXTRA = []  # (prompt, answer) pairs from the LM's own runs (DAgger), see tinyllm/maze_dagger.py


def maze_example(r):
    """One (prompt, answer) pair: a state reached by a mix of brains, labelled by the oracle.

    The states come from the oracle itself, random moves, a naive exit-seeker that loops, and the
    hand-written greedy rule (so the data also contains being lost, loops and dead ends; this is
    the same idea as DAgger). Corridors and dead ends with only one way to go are easy, so most of
    them are skipped and junctions are kept."""
    if EXTRA and r.random() < 0.5:
        x, y = r.choice(EXTRA)
        return f"M:{x}", y
    for _ in range(20):
        w, h = r.randint(4, 9), r.randint(4, 9)
        maze = make_maze(w, h, seed=r.choice(TRAIN_SEEDS), loops=r.choice([0.0, 0.05, 0.1, 0.2]))
        dist = maze.distances()
        run = MazeRun(maze)
        eps = r.choice([0.0, 0.2, 0.4, 0.7])
        kind = r.random()
        seeker = goal_seeker(r)

        def behave(st):
            if kind < 0.4:
                return r.choice([d for d in DIRS if st["obs"][d] is not None]) if r.random() < eps \
                    else oracle_move(maze, run.cell, dist)
            if kind < 0.7:
                return seeker(st)
            return greedy_rule(st)
        for _ in range(r.randint(0, 4 * (w + h))):
            if run.cell == maze.goal:
                break
            run.step(behave)
        if run.cell == maze.goal:
            continue
        st = run.state()
        if sum(st["obs"][d] is not None for d in DIRS) >= 2 or r.random() < 0.25:
            break
    return f"M:{maze_prompt(st['obs'])}", oracle_move(maze, run.cell, dist)

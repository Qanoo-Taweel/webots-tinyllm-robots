"""Tests for the maze task (drone) and the new sumo parts (ring-edge camera, learning from games).

Run from the repository root:  python -m pytest tests
No simulator needed.
"""
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ardupilot"))

from tinyllm.maze import (DIRS, EVAL_SEEDS, LMPilot, MazeRun, greedy_rule, make_maze, maze_example,  # noqa: E402
                          maze_prompt, observation, oracle_move)
from tinyllm.runtime import CommandParser  # noqa: E402
import maze_flight as mf  # noqa: E402
from maze_flight import TEST_MAZES, clearance, fly_maze, sense, to_metres, wall_segments_m  # noqa: E402

get_maze = mf.test_maze


MIN_SOLVED_OF_20 = 15  # see eval/maze_results.json for the full 200-maze result


@pytest.fixture(scope="module")
def parser():
    return CommandParser()


# --------------------------------------------------------------------------- maze basics
@pytest.mark.parametrize("seed", range(20))
def test_every_cell_reachable_and_goal_far(seed):
    m = make_maze(6, 7, seed=seed, loops=0.1)
    dist = m.distances()
    assert len(dist) == 6 * 7  # perfect maze + loops: everything connected
    assert abs(m.goal[0] - m.start[0]) + abs(m.goal[1] - m.start[1]) >= (6 + 7) // 2


def test_goal_is_not_always_in_the_same_direction():
    dirs = set()
    for s in range(60):
        m = make_maze(6, 6, seed=s)
        dirs.add((np.sign(m.goal[0] - m.start[0]), np.sign(m.goal[1] - m.start[1])))
    assert len(dirs) >= 4


def test_oracle_follows_a_shortest_path():
    m = make_maze(8, 8, seed=3, loops=0.1)
    run = MazeRun(m)
    out = run.run(lambda st: oracle_move(m, run.cell))
    assert out["reached"] and out["steps"] == out["optimal"]


def test_prompt_uses_only_characters_the_model_knows(parser):
    vocab = set(parser.lm.cfg["tokenizer"]["chars"])
    r = random.Random(0)
    for _ in range(300):
        x, y = maze_example(r)
        assert set(x[2:].lower()) <= vocab and y in DIRS


def test_test_mazes_are_not_training_mazes():
    assert all(TEST_MAZES[k]["seed"] >= 500000 for k in TEST_MAZES)
    assert min(EVAL_SEEDS) >= 500000


# --------------------------------------------------------------------------- safety check
def test_move_into_wall_is_refused_and_replaced():
    m = make_maze(5, 5, seed=1)
    run = MazeRun(m)
    st = run.state()
    wall = next((d for d in DIRS if st["obs"][d] is None), None)
    assert wall is not None
    before = run.cell
    run.step(lambda s: wall)
    assert run.overrides == 1 and not run.decisions[-1]["safe"]
    assert m.neighbour(before, run.decisions[-1]["answer"]) == run.cell
    assert run.decisions[-1]["answer"] != wall


def test_nonsense_answer_is_refused():
    run = MazeRun(make_maze(5, 5, seed=2))
    run.step(lambda s: "fly to the moon")
    assert run.overrides == 1


def test_budget_stops_a_looping_brain():
    m = make_maze(5, 5, seed=4)
    out = MazeRun(m).run(lambda st: next(d for d in DIRS if st["obs"][d] is not None))
    assert out["steps"] <= 4 * 25 + 1


# --------------------------------------------------------------------------- simulated sensors
@pytest.mark.parametrize("k", sorted(TEST_MAZES))
def test_range_sensors_match_the_map_in_every_cell(k):
    m = get_maze(k)
    walls = wall_segments_m(m)
    for x in range(m.w):
        for y in range(m.h):
            s = sense(walls, to_metres(m, (x, y)))
            assert all(s[d] == m.is_open((x, y), d) for d in DIRS)


def test_sensors_still_right_with_2m_drift():
    m = get_maze(2)
    walls = wall_segments_m(m)
    n, e = to_metres(m, m.start)
    s = sense(walls, (n + 2.0, e - 2.0))
    assert all(s[d] == m.is_open(m.start, d) for d in DIRS)


def test_cell_centre_is_half_a_cell_from_walls():
    m = get_maze(1)
    assert clearance(wall_segments_m(m), to_metres(m, m.start)) == pytest.approx(5.0)


# --------------------------------------------------------------------------- the tiny LM in the maze
def test_lm_answers_a_direction(parser):
    m = make_maze(6, 6, seed=500010)
    obs = observation(m, m.start, {m.start: 1})
    answer, ms = parser.maze(obs)
    assert answer in DIRS and ms > 0


def test_lm_solves_most_unseen_mazes(parser):
    """Short version of tinyllm/maze_eval.py (20 of the 200 test mazes)."""
    ok = 0
    pilot = LMPilot(parser)
    for seed in list(EVAL_SEEDS)[:20]:
        r = random.Random(seed)
        m = make_maze(r.randint(5, 8), r.randint(5, 8), seed=seed, loops=r.choice([0.0, 0.1]))
        pilot.reset()
        ok += MazeRun(m).run(pilot)["reached"]
    assert ok >= MIN_SOLVED_OF_20


def test_lm_probabilities_and_sampling_in_repeated_situations(parser):
    m = make_maze(6, 6, seed=500011)
    obs = observation(m, m.start, {m.start: 1})
    probs = parser.maze_probs(obs)
    assert set(probs) == set(DIRS) and abs(sum(probs.values()) - 1) < 1e-6
    pilot = LMPilot(parser, seed=1)
    st = {"obs": obs, "heading": "north"}
    first = pilot(st)
    assert first == parser.maze(obs)[0] and pilot.sampled == 0  # first time: the LM's normal answer
    for _ in range(5):
        pilot(st)
    assert pilot.sampled == 5  # same situation again: drawn from the LM's probabilities


def test_lm_flies_test_maze_with_fake_kontrol(parser):
    """Whole SITL loop with a fake kontrol.py that 'flies' perfectly: exit reached, then land."""
    m = get_maze(1)
    pos = {"n": 0.0, "e": 0.0}
    calls = []

    def goto(north, east, altitude):
        calls.append("goto")
        pos["n"], pos["e"] = north, east

    vehicle = SimpleNamespace(recv_match=lambda **kw: SimpleNamespace(x=pos["n"], y=pos["e"], z=-10.0,
                                                                      get_type=lambda: "LOCAL_POSITION_NED"))
    k = SimpleNamespace(vehicle=vehicle, set_mode=lambda m_: calls.append("mode"), arm=lambda: calls.append("arm"),
                        takeoff=lambda a: calls.append("takeoff"), goto=goto, land=lambda: calls.append("land"))
    log = SimpleNamespace(target=None, step=0)
    brain = LMPilot(parser)
    run, *_ = fly_maze(k, m, brain, log)
    assert run.cell == m.goal and calls[-1] == "land" and run.overrides == 0


def test_fly_maze_lands_if_goto_fails(parser):
    from llm_flight import FlightError
    calls = []

    def goto(**kw):
        raise RuntimeError("Hedefe ulasilamadi")
    vehicle = SimpleNamespace(recv_match=lambda **kw: SimpleNamespace(x=0.0, y=0.0, z=-10.0,
                                                                      get_type=lambda: "LOCAL_POSITION_NED"))
    k = SimpleNamespace(vehicle=vehicle, set_mode=lambda m_: calls.append("mode"), arm=lambda: None,
                        takeoff=lambda a: None, goto=goto, land=lambda: calls.append("land"))
    with pytest.raises(FlightError):
        fly_maze(k, get_maze(1), greedy_rule, SimpleNamespace(target=None, step=0))
    assert calls[-1] == "land"


# --------------------------------------------------------------------------- sumo: ring edge from the bottom camera
def _edge_fraction():
    src = open(os.path.join(ROOT, "sumo", "participant", "participant.py"), encoding="utf-8").read()
    ns = {"np": np}
    exec(src[src.index("def edge_fraction"):src.index("def find_motion_dirs")], ns)  # no Webots import needed
    return ns["edge_fraction"]


def test_edge_feature_on_synthetic_images():
    ef = _edge_fraction()
    ring = np.zeros((120, 160, 3), np.uint8) + np.array([235, 222, 196], np.uint8)  # cream ring
    assert ef(ring) == 0.0
    near = ring.copy()
    near[60:] = (120, 70, 40)  # brown parquet fills the lower half
    assert ef(near) > 0.9
    band = ring.copy()
    band[60:70] = (230, 50, 20)  # red border band
    assert 0.1 < ef(band) < 0.25


def test_edge_feature_matches_the_webots_calibration_frames():
    cal = json.load(open(os.path.join(ROOT, "eval", "sumo_edge_calibration.json")))
    walking_to_border = [fr for fr in cal["frames"] if fr["head_x"] > 0]  # the robot faced +x in that game
    assert len(walking_to_border) >= 8
    for fr in walking_to_border:
        if fr["dist_to_border_m"] > 0.6:
            assert fr["edge_fraction"] <= cal["threshold"]  # far from the border: never "near"
        if fr["dist_to_border_m"] < 0.2:
            assert fr["edge_fraction"] > cal["threshold"]   # right at the border: always "near"


# --------------------------------------------------------------------------- sumo: learning from games
def test_sumo_learning_picks_the_action_that_worked(tmp_path):
    from tinyllm import sumo_learn
    state = {"sty": "agg", "opp": "none", "dist": "far", "me": "up", "edge": "near", "t": "mid"}
    # teacher says back_to_center here; in these fake games back_to_center makes us fall, turn_left does not
    for g in range(3):
        d = tmp_path / f"fake_{g}"
        d.mkdir()
        decs, rows, t = [], ["t,red_x,red_y,red_z,blue_x,blue_y,blue_z,red_ko,blue_ko"], 0.0
        for i in range(10):
            a = "back_to_center" if i % 2 == 0 else "turn_left"
            decs.append(json.dumps({"t": t, "state": state, "action": a, "source": "explore"}))
            for k in range(30):
                tt = t + k * 0.1
                ko = int(k * 100) if a == "back_to_center" else 0
                rows.append(f"{tt:.1f},0.0,0.0,0.5,0.5,0.0,0.5,{ko},0")
            t += 3.0
        (d / "decisions.jsonl").write_text("\n".join(decs) + "\n")
        (d / "positions.csv").write_text("\n".join(rows) + "\n")
    labels, changes, _ = sumo_learn.learn([str(tmp_path / f"fake_{g}") for g in range(3)])
    key = ("none", "far", "up", "near")
    assert changes[key]["new"] == "turn_left" and changes[key]["teacher"] == "back_to_center"
    assert labels["sty=agg opp=none dist=far me=up edge=near t=mid"] == "turn_left"
    assert "sty=def opp=none dist=far me=up edge=near t=mid" not in labels  # "be careful" keeps the teacher

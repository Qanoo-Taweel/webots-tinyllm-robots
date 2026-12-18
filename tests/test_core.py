"""Unit tests: the command language, the safety rules and the trained tiny LM.

Run from the repository root:  python -m pytest tests
Only numpy and pytest are needed (no simulator, no PyTorch).
"""
import csv
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ardupilot"))

from tinyllm.data import SUMO_ACTIONS, all_sumo_states, sumo_teacher  # noqa: E402
from tinyllm.dsl import LimitError, PlanError, parse_dsl, regex_baseline, to_waypoints  # noqa: E402
from tinyllm.runtime import CommandParser  # noqa: E402
from llm_flight import plan_to_steps  # noqa: E402  (does not import kontrol.py, no simulator needed)


@pytest.fixture(scope="module")
def parser():
    return CommandParser()


def read_tsv(name):
    with open(os.path.join(ROOT, "eval", name), encoding="utf-8") as f:
        return [row for row in csv.reader(f, delimiter="\t") if row and not row[0].startswith("#")]


# --------------------------------------------------------------------------- command language
def test_parse_valid_plan():
    acts = parse_dsl("takeoff 10;square 20 x2;land")
    assert [a["type"] for a in acts] == ["takeoff", "shape", "land"]
    assert acts[1]["repeat"] == 2


@pytest.mark.parametrize("bad", ["", "fly away", "takeoff", "square 20;land;takeoff 5;takeoff 6"])
def test_parse_rejects_malformed(bad):
    with pytest.raises(PlanError):
        parse_dsl(bad)


@pytest.mark.parametrize("unsafe", ["takeoff 200", "square 500", "hover 120", "goto 90 0", "square 5 x9"])
def test_limits_are_refused(unsafe):
    with pytest.raises(LimitError):
        parse_dsl(unsafe)


def test_stay_must_be_last_and_not_with_land():
    parse_dsl("square 20;stay")
    for bad in ("stay;square 20", "square 20;stay;land"):
        with pytest.raises(PlanError):
            parse_dsl(bad)


def test_square_path_is_closed():
    wps = to_waypoints(parse_dsl("takeoff 2;square 4"))
    xs = [w[0] for w in wps]
    ys = [w[1] for w in wps]
    assert wps[0][:2] == wps[-1][:2] == (0.0, 0.0)  # starts and ends at the take-off point
    assert max(xs) - min(xs) == pytest.approx(4) and max(ys) - min(ys) == pytest.approx(4)


def test_flight_steps_start_with_takeoff_and_end_with_land():
    steps = plan_to_steps(parse_dsl("takeoff 10;square 20;land"))
    assert steps[0] == ("takeoff", 10.0)
    assert steps[-1] == ("land",)
    assert all(s[0] == "goto" for s in steps[1:-1])


def test_stay_never_lands():
    steps = plan_to_steps(parse_dsl("forward 10;stay"))
    assert steps[-1] == ("stay",)
    assert ("land",) not in steps


# --------------------------------------------------------------------------- trained model
@pytest.mark.parametrize("sentence,expected", read_tsv("sitl_commands.tsv"))
def test_model_on_the_sitl_commands(parser, sentence, expected):
    assert parser.drone(sentence)["dsl"] == expected


# Known model mistakes on the held-out sets (also listed in README "Limitations").
# strict=True: if a retrained model gets one right, the test fails and this list must be updated.
KNOWN_FAILS = {"deliver this package to my friend"}


@pytest.mark.parametrize("sentence,expected", [
    pytest.param(t, g, marks=pytest.mark.xfail(strict=True, reason="known model mistake")) if t in KNOWN_FAILS else (t, g)
    for t, g in read_tsv("handwritten_safety.tsv")])
def test_model_on_safety_sentences(parser, sentence, expected):
    out = parser.drone(sentence)
    if expected == "reject":
        assert out.get("refused") and out["actions"] == []
    else:
        assert out["dsl"] == expected


def test_height_and_square_without_ending(parser):
    """Regression: before the second fine-tune these were refused ('reject')."""
    assert parser.drone("10 metre yükseklikte 20 metre kare çiz")["dsl"] == "takeoff 10;square 20"
    assert parser.drone("20 metre yükseklikte 30 metre kare çiz")["dsl"] == "takeoff 20;square 30"


def test_turkish_suffix_negation(parser):
    """'in' = land, 'inme' = do not land: one letter changes the meaning."""
    assert parser.drone("10 metre ileri git ve in")["dsl"].endswith("land")
    assert parser.drone("10 metre ileri git ama inme")["dsl"].endswith("stay")


def test_regex_baseline_misses_turkish():
    """The reason we use a language model: simple rules do not handle Turkish."""
    assert regex_baseline("10 metre yükseklikte 20 metre kare çiz sonra in") != "takeoff 10;square 20;land"


def test_sumo_policy_matches_teacher_or_learned_label(parser):
    """The LM copies the rule teacher, except in the situations where real Webots games showed a
    better move (eval/sumo_learned_labels.json, made by tinyllm/sumo_learn.py)."""
    import json
    from tinyllm.data import sumo_state_str
    learned = json.load(open(os.path.join(ROOT, "eval", "sumo_learned_labels.json")))["labels"]
    states = list(all_sumo_states())
    checked = states[::12] + [s for s in states if sumo_state_str(s) in learned]
    for s in checked:  # every 12th of the 576 states keeps the test fast, plus every learned one
        action = parser.sumo(s)
        assert action in SUMO_ACTIONS
        assert action == learned.get(sumo_state_str(s), sumo_teacher(s))


def test_learned_labels_differ_from_teacher():
    """Learning from games really changed something (otherwise the LM would only copy the table)."""
    import json
    from tinyllm.data import sumo_state_str
    learned = json.load(open(os.path.join(ROOT, "eval", "sumo_learned_labels.json")))["labels"]
    changed = [s for s in all_sumo_states() if sumo_state_str(s) in learned
               and learned[sumo_state_str(s)] != sumo_teacher(s)]
    assert changed

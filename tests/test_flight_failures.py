"""Failure cases for the drone script, with a fake kontrol.py (no simulator needed).

Each test plays one thing that can go wrong in a real flight and checks that the drone
never keeps flying without a plan: it either does not take off, or it lands.
"""
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ardupilot"))

from llm_flight import FlightError, fly, plan_to_steps  # noqa: E402
from tinyllm.dsl import parse_dsl  # noqa: E402


class FakeVehicle:
    def __init__(self, has_position=True):
        self.has_position = has_position

    def recv_match(self, type=None, blocking=True, timeout=None):  # noqa: A002
        if type == "LOCAL_POSITION_NED" and self.has_position:
            return SimpleNamespace(x=0.0, y=0.0, z=-10.0, get_type=lambda: "LOCAL_POSITION_NED")
        return None


class FakeKontrol:
    """Records the calls the course kontrol.py would get; `fail` makes one call raise."""

    def __init__(self, fail=None, fail_at=1, has_position=True):
        self.vehicle = FakeVehicle(has_position)
        self.calls, self.fail, self.fail_at, self.count = [], fail, fail_at, {}

    def _call(self, name, *args):
        self.calls.append(name)
        self.count[name] = self.count.get(name, 0) + 1
        if self.fail and self.fail[0] == name and self.count[name] == self.fail_at:
            raise self.fail[1]

    def set_mode(self, mode):
        self._call("set_mode")

    def arm(self):
        self._call("arm")

    def takeoff(self, alt):
        self._call("takeoff")

    def goto(self, north, east, altitude):
        self._call("goto")

    def land(self):
        self._call("land")


class FakeLog:
    target, step = (0.0, 0.0, 0.0), 0


def steps(dsl):
    return plan_to_steps(parse_dsl(dsl))


def test_normal_flight_ends_with_landing():
    k = FakeKontrol()
    fly(k, steps("takeoff 10;square 20;land"), FakeLog())
    assert k.calls[:3] == ["set_mode", "arm", "takeoff"]
    assert k.calls[-1] == "land" and k.calls.count("land") == 1


def test_no_position_from_drone_never_arms():
    """Simulator not running or wrong port: stop before the motors start."""
    k = FakeKontrol(has_position=False)
    with pytest.raises(RuntimeError, match="Is the simulator running"):
        fly(k, steps("square 20;land"), FakeLog())
    assert "arm" not in k.calls


def test_arming_refused_does_not_take_off():
    k = FakeKontrol(fail=("arm", RuntimeError("Arac arm edilemedi")))
    with pytest.raises(RuntimeError):
        fly(k, steps("square 20;land"), FakeLog())
    assert "takeoff" not in k.calls


def test_takeoff_refused_lands():
    k = FakeKontrol(fail=("takeoff", RuntimeError("Kalkis komutu reddedildi")))
    with pytest.raises(FlightError):
        fly(k, steps("square 20;land"), FakeLog())
    assert k.calls[-1] == "land"


def test_waypoint_not_reached_lands():
    """kontrol.goto times out (wind, blocked, bad target): land, do not continue the shape."""
    k = FakeKontrol(fail=("goto", RuntimeError("Hedefe ulasilamadi")), fail_at=3)
    with pytest.raises(FlightError, match="failsafe landing done"):
        fly(k, steps("takeoff 10;square 20;land"), FakeLog())
    assert k.calls.count("goto") == 3 and k.calls[-1] == "land"


def test_ctrl_c_in_the_air_lands():
    k = FakeKontrol(fail=("goto", KeyboardInterrupt()), fail_at=2)
    with pytest.raises(FlightError, match="stopped by the user"):
        fly(k, steps("takeoff 10;square 20;land"), FakeLog())
    assert k.calls[-1] == "land"


def test_failed_failsafe_landing_is_reported():
    """Link lost: even the landing command fails. The error must say so, not hide it."""
    k = FakeKontrol(fail=("goto", RuntimeError("Hedefe ulasilamadi")))
    k.land = lambda: (_ for _ in ()).throw(RuntimeError("Inis tamamlanamadi"))
    with pytest.raises(FlightError, match="failsafe landing FAILED"):
        fly(k, steps("square 20;land"), FakeLog())


def test_no_land_in_sentence_lands_for_safety():
    k = FakeKontrol()
    fly(k, steps("square 20"), FakeLog())
    assert k.calls[-1] == "land"


def test_stay_keeps_hovering():
    k = FakeKontrol()
    fly(k, steps("square 20;stay"), FakeLog())
    assert "land" not in k.calls

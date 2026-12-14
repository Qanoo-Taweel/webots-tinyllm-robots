"""Humanoid Robot Wrestling (webots.cloud) participant: a NAO whose strategy is chosen by a tiny LM.

Every time the current motion finishes, the robot
  1. reads its sensors and writes a short state string, e.g.
        "sty=agg opp=center dist=near me=up edge=safe t=mid"
  2. asks the tiny LM for one action:
        get_up, back_to_center, push, advance, turn_left, turn_right, search, explore
  3. plays the matching NAO motion file.

The "coach" sentence in coach.txt (English or Turkish, e.g. "be aggressive")
is read once at the start and turned into a style by the same tiny LM.

How to use: copy this folder into controllers/participant/ of your fork of
https://github.com/cyberbotics/wrestling (see sumo/README.md).
"""
import math
import os
import sys

import numpy as np
from controller import Motion, Robot

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..")):  # packaged copy first, then the repo root
    if os.path.isdir(os.path.join(p, "tinyllm")):
        sys.path.insert(0, p)
        break
from tinyllm.runtime import CommandParser  # noqa: E402

RING_RADIUS = 1.0      # metres; used only if the robot has a GPS. Check it in the competition world.
EDGE_MARGIN = 0.25     # "edge=near" when closer than this to the ring edge
STYLE_SHORT = {"aggressive": "agg", "defensive": "def", "explore": "exp", "balanced": "bal"}

MOTION_CANDIDATES = {
    "advance": ["Forwards50.motion", "Forwards.motion"],
    "push": ["Forwards.motion", "Forwards50.motion"],
    "turn_left": ["TurnLeft40.motion", "TurnLeft60.motion"],
    "turn_right": ["TurnRight40.motion", "TurnRight60.motion"],
    "search": ["TurnLeft60.motion", "TurnLeft40.motion"],
    "back": ["Backwards.motion"],
    "stand_front": ["StandUpFromFront.motion", "GetUpFront.motion"],
    "stand_back": ["StandUpFromBack.motion", "GetUpBack.motion", "StandUpFromFront.motion"],
    "side_left": ["SideStepLeft.motion"],
}


def find_motion_dirs():
    dirs = [os.path.join(HERE, "motions"), os.path.join(HERE, "..", "motions")]
    home = os.environ.get("WEBOTS_HOME", "/usr/local/webots")
    dirs.append(os.path.join(home, "projects", "robots", "softbank", "nao", "motions"))
    return [d for d in dirs if os.path.isdir(d)]


class TinyLMWrestler(Robot):
    def __init__(self):
        super().__init__()
        self.dt = int(self.getBasicTimeStep())
        self.camera = self._device("CameraTop")
        self.imu = self._device("inertial unit")
        self.gps = self._device("gps")
        # The competition NAO has no inertial unit, only an accelerometer: use it for fall detection.
        self.acc = self._device("accelerometer")
        for d in (self.camera, self.imu, self.gps, self.acc):
            if d is not None:
                d.enable(4 * self.dt)
        self.motions = self._load_motions()
        self.current = None
        packaged = os.path.join(HERE, "weights")
        self.lm = CommandParser(packaged) if os.path.isdir(packaged) else CommandParser()
        coach_file = os.path.join(HERE, "coach.txt")
        sentence = open(coach_file, encoding="utf-8").read().strip() if os.path.exists(coach_file) else "be aggressive"
        self.style = self.lm.coach(sentence)
        print(f'[tiny LM] coach said "{sentence}" -> style {self.style}')
        self.explore_flip = False

    def _device(self, name):
        names = [d.getName() for d in (self.getDeviceByIndex(i) for i in range(self.getNumberOfDevices()))]
        return self.getDevice(name) if name in names else None  # no warning for devices this NAO lacks

    def _load_motions(self):
        dirs = find_motion_dirs()
        found = {}
        for key, names in MOTION_CANDIDATES.items():
            for d in dirs:
                hit = next((os.path.join(d, n) for n in names if os.path.exists(os.path.join(d, n))), None)
                if hit:
                    found[key] = Motion(hit)
                    break
        missing = set(MOTION_CANDIDATES) - set(found)
        if missing:
            print("[warn] motion files not found:", sorted(missing), "searched", dirs)
        return found

    # ------------------------------------------------------------------ sensing
    def _opponent(self):
        """Very small vision heuristic: the largest blob that differs from the floor colour."""
        if self.camera is None:
            return "none", "far"
        w, h = self.camera.getWidth(), self.camera.getHeight()
        img = np.frombuffer(self.camera.getImage(), np.uint8).reshape(h, w, 4)[:, :, :3].astype(np.int16)
        roi = img[h // 4:, :, :]
        floor = np.median(roi.reshape(-1, 3), axis=0)
        diff = np.abs(roi - floor).sum(axis=2)
        sat = roi.max(axis=2) - roi.min(axis=2)
        mask = (diff > 90) & (sat > 60)  # coloured (red/blue) robot, not grey floor or sky
        frac = mask.mean()
        if frac < 0.01:
            return "none", "far"
        cx = np.nonzero(mask)[1].mean() / w
        opp = "left" if cx < 0.38 else "right" if cx > 0.62 else "center"
        dist = "near" if frac > 0.18 else "mid" if frac > 0.06 else "far"
        return opp, dist

    def _fallen(self):
        """(fallen?, sign): sign > 0 = fell on the front, < 0 = on the back or side."""
        if self.imu is not None:
            roll, pitch, _ = self.imu.getRollPitchYaw()
            return (abs(roll) > 1.0 or abs(pitch) > 1.0), pitch
        if self.acc is not None:  # same thresholds as the competition's own fall_detection.py
            ax, ay, _ = self.acc.getValues()
            if ax < -7:
                return True, 1.0
            if ax > 7 or abs(ay) > 7:
                return True, -1.0
        return False, 0.0

    def _edge(self):
        if self.gps is None:
            return "safe"
        x, y, _ = self.gps.getValues()
        return "near" if math.hypot(x, y) > RING_RADIUS - EDGE_MARGIN else "safe"

    def state(self):
        opp, dist = self._opponent()
        fallen, _ = self._fallen()
        t = self.getTime()
        return {"sty": STYLE_SHORT[self.style], "opp": opp, "dist": dist, "me": "fallen" if fallen else "up",
                "edge": self._edge(), "t": "early" if t < 60 else "mid" if t < 120 else "late"}

    # ------------------------------------------------------------------ acting
    def play(self, key):
        m = self.motions.get(key)
        if m is None:
            return
        if self.current is not None and not self.current.isOver():
            self.current.stop()
        m.setTime(0)
        m.play()
        self.current = m

    def act(self, action):
        if action == "get_up":
            _, pitch = self._fallen()
            self.play("stand_front" if pitch > 0 else "stand_back")
        elif action == "back_to_center":
            self.play("back")
        elif action == "explore":
            self.explore_flip = not self.explore_flip
            self.play("advance" if self.explore_flip else "turn_left")
        else:
            self.play(action)

    def run(self):
        last = None
        while self.step(self.dt) != -1:
            if self.getTime() < 1.0:
                continue
            if self.current is None or self.current.isOver():
                s = self.state()
                action = self.lm.sumo(s)
                if action != last:
                    print(f"[tiny LM] t={self.getTime():5.1f}s {s} -> {action}")
                    last = action
                self.act(action)


TinyLMWrestler().run()

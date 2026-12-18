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
import json
import math
import os
import random
import sys

import numpy as np
from controller import Motion, Robot

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "..")):  # packaged copy first, then the repo root
    if os.path.isdir(os.path.join(p, "tinyllm")):
        sys.path.insert(0, p)
        break
from tinyllm.data import SUMO_ACTIONS  # noqa: E402
from tinyllm.runtime import CommandParser  # noqa: E402

RING_HALF = 0.96       # metres: the ring is a 1.92 m square (WrestlingRing.proto), used only with a GPS
EDGE_MARGIN = 0.25     # "edge=near" when closer than this to the ring edge (GPS case)
EDGE_FRACTION = 0.18   # bottom-camera case: share of border/parquet pixels in the lower half of the image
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


def edge_fraction(rgb):
    """Share of pixels in the lower half of a bottom-camera RGB image that are NOT ring surface:
    the red border band or the brown parquet outside the ring."""
    im = rgb[rgb.shape[0] // 2:].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    band = (r > 150) & (g < 130) & (b < 100)
    parquet = (r + g + b < 420) & (r > g + 10) & (g > b) & ~band
    return float((band | parquet).mean())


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
        self.camera_bottom = self._device("CameraBottom")  # looks at the floor in front of the feet
        self.imu = self._device("inertial unit")
        self.gps = self._device("gps")
        # The competition NAO has no inertial unit, only an accelerometer: use it for fall detection.
        self.acc = self._device("accelerometer")
        for d in (self.camera, self.camera_bottom, self.imu, self.gps, self.acc):
            if d is not None:
                d.enable(4 * self.dt)
        self.motions = self._load_motions()
        self.current = None
        packaged = os.environ.get("TINYLM_WEIGHTS") or os.path.join(HERE, "weights")
        self.lm = CommandParser(packaged) if os.path.isdir(packaged) else CommandParser()
        # Local experiments only (scripts/run_sumo_league.py): decision log and exploration rate.
        self.log = open(os.environ["TINYLM_LOG"], "a") if os.environ.get("TINYLM_LOG") else None
        self.epsilon = float(os.environ.get("TINYLM_EPSILON", "0"))
        self.dump = os.environ.get("TINYLM_DUMP")
        self.try_actions = json.loads(os.environ.get("TINYLM_TRY", "{}"))  # {"opp|dist|me|edge": [actions]}
        coach_file = os.path.join(HERE, "coach.txt")
        sentence = open(coach_file, encoding="utf-8").read().strip() if os.path.exists(coach_file) else "be aggressive"
        self.style = self.lm.coach(sentence)
        print(f'[tiny LM] coach said "{sentence}" -> style {self.style}')
        self.explore_flip = False
        self.down_steps = 0
        self.hold_until = 0.0
        self.shoulders = {n: d for n in ("RShoulderRoll", "LShoulderRoll") for d in [self._device(n)] if d is not None}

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
        """"near" when the ring border is right in front of the feet.

        The competition NAO has no GPS, so we look at the floor with the bottom camera: the ring is
        cream, its border is a red band and outside it is brown parquet. If more than EDGE_FRACTION
        of the lower half of the image is band or parquet, the edge is less than about 0.45 m ahead
        (one Forwards50 motion walks about 0.45 m).
        (Calibrated on real Webots images; see eval/sumo_edge_calibration.json.)
        """
        if os.environ.get("TINYLM_EDGE") == "off":  # old behaviour, only for comparison games
            return "safe"
        if self.gps is not None:
            x, y, _ = self.gps.getValues()
            return "near" if max(abs(x), abs(y)) > RING_HALF - EDGE_MARGIN else "safe"
        if self.camera_bottom is None:
            return "safe"
        return "near" if edge_fraction(self._image(self.camera_bottom)) > EDGE_FRACTION else "safe"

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
            ax, ay = self.acc.getValues()[:2] if self.acc is not None else (0.0, 0.0)
            if self.imu is None and abs(ay) > 7 and abs(ax) <= 7 and self.shoulders:
                # Lying on its side: no stand-up motion works from there. Push with one arm to roll
                # onto the back first (same trick as the competition's fall_detection.py), then ask again.
                side = "RShoulderRoll" if ay < -7 else "LShoulderRoll"
                self.shoulders[side].setPosition(-1.2 if side[0] == "R" else 1.2)
                if self.current is not None and not self.current.isOver():
                    self.current.stop()
                self.current = None
                self.hold_until = self.getTime() + 1.0
                return
            self.play("stand_front" if pitch > 0 else "stand_back")
        elif action == "back_to_center":
            self.play("back")
        elif action == "explore":
            self.explore_flip = not self.explore_flip
            self.play("advance" if self.explore_flip else "turn_left")
        else:
            self.play(action)

    def _image(self, cam):
        w, h = cam.getWidth(), cam.getHeight()
        return np.frombuffer(cam.getImage(), np.uint8).reshape(h, w, 4)[:, :, 2::-1]  # BGRA -> RGB

    def run(self):
        last = None
        next_dump = 0.0
        while self.step(self.dt) != -1:
            if self.getTime() < 1.0:
                continue
            if self.dump and self.getTime() >= next_dump:  # calibration images (local experiments only)
                next_dump = self.getTime() + 2.0
                for name, cam in (("top", self.camera), ("bottom", self.camera_bottom)):
                    if cam is not None:
                        np.save(os.path.join(self.dump, f"{name}_{self.getTime():06.1f}.npy"), self._image(cam))
            walking = (self.current is not None and not self.current.isOver()
                       and self.current is not self.motions.get("stand_front")
                       and self.current is not self.motions.get("stand_back"))
            self.down_steps = self.down_steps + 1 if (walking and self._fallen()[0]) else 0
            if self.down_steps * self.dt >= 500:  # lying down for 0.5 s, not just a bump
                # Knocked down while walking: stop the motion and ask the LM again right away
                # (otherwise the knock-out clock runs for the rest of the motion, up to 7 s).
                self.current.stop()
                self.current = None
                self.down_steps = 0
            if self.getTime() < self.hold_until:  # rolling from the side onto the back
                continue
            if self.current is None or self.current.isOver():
                s = self.state()
                action, source = self.lm.sumo(s), "lm"
                key = "|".join(s[k] for k in ("opp", "dist", "me", "edge"))
                if key in self.try_actions and random.random() < 0.6:  # targeted test of a few candidates
                    action, source = random.choice(self.try_actions[key]), "explore"
                elif self.epsilon and s["me"] == "up" and random.random() < self.epsilon:
                    action, source = random.choice([a for a in SUMO_ACTIONS if a != "get_up"]), "explore"
                if action != last:
                    print(f"[tiny LM] t={self.getTime():5.1f}s {s} -> {action}")
                    last = action
                if self.log:
                    self.log.write(json.dumps({"t": round(self.getTime(), 2), "state": s, "action": action,
                                               "source": source}) + "\n")
                    self.log.flush()
                self.act(action)


TinyLMWrestler().run()

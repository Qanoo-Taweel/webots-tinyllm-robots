"""Webots controller: a DJI Mavic 2 Pro that flies the path a tiny LM reads from a sentence.

Where the command comes from (first one found wins):
  1. the robot's `customData` field in the world file (edit it in the scene tree)
  2. the file  webots/command.txt
Flight log: webots/flight_log.csv (planned and flown positions) -> plot with scripts/plot_flight.py

The low-level stabilisation (roll / pitch / yaw / altitude) follows the
structure of the official Webots `mavic2pro_patrol` Python sample. The tiny LM
only produces the plan; it is never inside the fast control loop.
"""
import csv
import math
import os
import sys

from controller import Robot  # provided by Webots

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from tinyllm.dsl import to_waypoints  # noqa: E402
from tinyllm.runtime import CommandParser  # noqa: E402


def clamp(v, lo, hi):
    return max(lo, min(v, hi))


class LLMDrone(Robot):
    K_VERTICAL_THRUST = 68.5  # thrust that roughly lifts the drone
    K_VERTICAL_OFFSET = 0.6
    K_VERTICAL_P = 3.0
    K_ROLL_P = 50.0
    K_PITCH_P = 30.0
    MAX_YAW_DISTURBANCE = 0.4
    MAX_PITCH_DISTURBANCE = -1.0
    TARGET_PRECISION = 0.25  # metres: when a waypoint counts as reached

    def __init__(self):
        super().__init__()
        self.dt = int(self.getBasicTimeStep())
        self.imu = self.getDevice("inertial unit")
        self.gps = self.getDevice("gps")
        self.gyro = self.getDevice("gyro")
        for d in (self.imu, self.gps, self.gyro):
            d.enable(self.dt)
        self.motors = [self.getDevice(n) for n in
                       ("front left propeller", "front right propeller", "rear left propeller", "rear right propeller")]
        for m in self.motors:
            m.setPosition(float("inf"))
            m.setVelocity(1)

    def read_command(self):
        text = (self.getCustomData() or "").strip()
        path = os.path.join(ROOT, "webots", "command.txt")
        if not text and os.path.exists(path):
            text = open(path, encoding="utf-8").read().strip()
        return text or "fly a 2 meter square at 1.5 meters then land"

    def run(self):
        command = self.read_command()
        plan = CommandParser().drone(command)
        print(f'[tiny LM] "{command}"')
        print(f"[tiny LM] -> {plan['dsl']}   ({plan['source']}, {plan['ms']} ms)")
        self.step(self.dt)
        x0, y0, _ = self.gps.getValues()
        waypoints = to_waypoints(plan["actions"], start=(x0, y0))
        print(f"[planner] {len(waypoints)} waypoints")

        log = open(os.path.join(ROOT, "webots", "flight_log.csv"), "w", newline="")
        w = csv.writer(log)
        w.writerow(["t", "x", "y", "z", "wx", "wy", "wz", "wp_index"])

        i, hold_until, landed = 0, None, False
        while self.step(self.dt) != -1:
            t = self.getTime()
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x, y, z = self.gps.getValues()
            roll_acc, pitch_acc, _ = self.gyro.getValues()
            wx, wy, wz, hold = waypoints[min(i, len(waypoints) - 1)]

            yaw_dist = pitch_dist = 0.0
            dist_xy = math.hypot(wx - x, wy - y)
            if z > 0.8 * wz - 0.2 or wz < 0.3:  # move only once near the target height
                if dist_xy > self.TARGET_PRECISION:
                    angle = math.atan2(wy - y, wx - x) - yaw
                    angle = (angle + math.pi) % (2 * math.pi) - math.pi
                    yaw_dist = self.MAX_YAW_DISTURBANCE * angle / (2 * math.pi)
                    # fly forward when facing the target, slow down near it
                    speed = clamp(dist_xy, 0.3, 1.0)
                    pitch_dist = clamp(math.log10(abs(angle) + 1e-6), self.MAX_PITCH_DISTURBANCE, 0.1) * speed
                elif abs(wz - z) < 0.25 or wz < 0.3:
                    if hold_until is None:
                        hold_until = t + hold
                    if t >= hold_until and i < len(waypoints) - 1:
                        i, hold_until = i + 1, None

            if wz < 0.05 and z < 0.25 and i == len(waypoints) - 1:  # landed: stop motors
                if not landed:
                    print(f"[drone] landed at t={t:.1f}s")
                    landed = True
                for m in self.motors:
                    m.setVelocity(0)
                w.writerow([round(t, 3), x, y, z, wx, wy, wz, i])
                continue

            target_alt = max(wz, 0.05)
            roll_in = self.K_ROLL_P * clamp(roll, -1, 1) + roll_acc
            pitch_in = self.K_PITCH_P * clamp(pitch, -1, 1) + pitch_acc + pitch_dist
            yaw_in = yaw_dist
            vertical_in = self.K_VERTICAL_P * pow(clamp(target_alt - z + self.K_VERTICAL_OFFSET, -1, 1), 3.0)
            base = self.K_VERTICAL_THRUST + vertical_in
            fl = base - yaw_in + pitch_in - roll_in
            fr = base + yaw_in + pitch_in + roll_in
            rl = base + yaw_in - pitch_in - roll_in
            rr = base - yaw_in - pitch_in + roll_in
            self.motors[0].setVelocity(fl)
            self.motors[1].setVelocity(-fr)
            self.motors[2].setVelocity(-rl)
            self.motors[3].setVelocity(rr)
            w.writerow([round(t, 3), x, y, z, wx, wy, wz, i])
        log.close()


LLMDrone().run()

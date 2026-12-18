"""Play our tiny-LM wrestler against the six official example opponents in real Webots.

    python scripts/run_sumo_league.py --wrestling ~/wrestling --opponents-dir ~/opponents \
        --games 3 --out eval/sumo_league

<wrestling> is a clone of https://github.com/cyberbotics/wrestling and <opponents-dir> holds clones of
https://github.com/cyberbotics/wrestling-{alice,bob,charlie,david,eve,fatima}.

For every game the script
  1. copies the wrestling project to a temporary folder,
  2. puts our packaged participant in controllers/participant/ (red robot),
  3. puts the opponent's own participant code in controllers/opponent/ (blue robot),
  4. adds a few lines to the *copy* of the referee so it also writes both robots' head positions
     to a CSV file every 0.1 s (used to measure what each LM decision caused; the robots never see it),
  5. runs Webots headless and reads the official referee result.

Output in --out: one folder per game with
  result.json     opponent, winner, referee line, coverage, game length
  decisions.jsonl every tiny-LM decision: time, state string, action, source
  positions.csv   referee ground truth (head x, y, z of red and blue)
and a summary file league.json.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OPPONENTS = ["alice", "bob", "charlie", "david", "eve", "fatima"]

REFEREE_PATCH_INIT = """        self.ko_count = [0] * 2
        self._track = open(os.environ['REFEREE_TRACK'], 'w') if 'REFEREE_TRACK' in os.environ else None
        if self._track:
            self._track.write('t,red_x,red_y,red_z,blue_x,blue_y,blue_z,red_ko,blue_ko\\n')
"""
REFEREE_PATCH_STEP = """            if self._track and time % 100 == 0:
                r, b = self.robot[0].getPosition(), self.robot[1].getPosition()
                self._track.write('%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d\\n' % (
                    time / 1000, r[0], r[1], r[2], b[0], b[1], b[2], self.ko_count[0], self.ko_count[1]))
                self._track.flush()
            if self.step(time_step) == -1"""


def package(dest):
    """Same as scripts/package_sumo.sh, in Python so it also works on Windows."""
    shutil.copytree(os.path.join(ROOT, "sumo", "participant"), dest,
                    ignore=shutil.ignore_patterns("__pycache__", "tinyllm", "weights"))
    os.makedirs(os.path.join(dest, "tinyllm"))
    os.makedirs(os.path.join(dest, "weights"))
    for f in ("__init__.py", "dsl.py", "data.py", "maze.py", "tokenizer.py", "runtime.py"):
        shutil.copy(os.path.join(ROOT, "tinyllm", f), os.path.join(dest, "tinyllm"))
    for f in ("tinyllm.npz", "config.json"):
        shutil.copy(os.path.join(ROOT, "weights", f), os.path.join(dest, "weights"))


def prepare(wrestling, opponent_repo, workdir, coach):
    world = os.path.join(workdir, "wrestling")
    shutil.copytree(wrestling, world, ignore=shutil.ignore_patterns(".git"))
    part = os.path.join(world, "controllers", "participant")
    shutil.rmtree(part)
    package(part)
    with open(os.path.join(part, "coach.txt"), "w", encoding="utf-8") as f:
        f.write(coach)
    opp = os.path.join(world, "controllers", "opponent")
    shutil.rmtree(opp)
    shutil.copytree(os.path.join(opponent_repo, "controllers", "participant"), opp)
    os.rename(os.path.join(opp, "participant.py"), os.path.join(opp, "opponent.py"))
    ref = os.path.join(world, "controllers", "referee", "referee.py")
    src = open(ref).read()
    src = src.replace("        self.ko_count = [0] * 2\n", REFEREE_PATCH_INIT, 1)
    src = src.replace("            if self.step(time_step) == -1", REFEREE_PATCH_STEP, 1)
    assert "REFEREE_TRACK" in src and "_track.write('%.1f" in src, "referee patch failed"
    open(ref, "w").write(src)
    return world


def webots_command(env, show):
    """Path of the Webots program: WEBOTS_HOME, then the usual install places (Linux, Windows, macOS)."""
    candidates = []
    if env.get("WEBOTS_HOME"):
        h = env["WEBOTS_HOME"]
        candidates += [os.path.join(h, "webots"), os.path.join(h, "msys64", "mingw64", "bin", "webots.exe"),
                       os.path.join(h, "Contents", "MacOS", "webots")]
    candidates += ["/usr/local/webots/webots", r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe",
                   "/Applications/Webots.app/Contents/MacOS/webots", shutil.which("webots") or ""]
    exe = next((c for c in candidates if c and os.path.exists(c)), None)
    if exe is None:
        sys.exit("Webots not found: set WEBOTS_HOME to the Webots folder")
    if show:  # live demo: normal window, real-time speed
        return [exe, "--mode=realtime", "--stdout", "--stderr"]
    cmd = [exe, "--batch", "--mode=fast", "--no-rendering", "--minimize", "--stdout", "--stderr"]
    if shutil.which("xvfb-run"):  # Linux server without a screen
        cmd = ["xvfb-run", "-a"] + cmd
    return cmd


def stop(proc):
    try:
        if os.name == "posix":
            os.killpg(proc.pid, 9)
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    except (ProcessLookupError, OSError):
        pass
    proc.wait()


def play(world, outdir, env_extra, timeout, show=False):
    env = dict(os.environ, **env_extra)
    env["TINYLM_LOG"] = os.path.join(outdir, "decisions.jsonl")
    env["REFEREE_TRACK"] = os.path.join(outdir, "positions.csv")
    cmd = webots_command(env, show) + [os.path.join(world, "worlds", "wrestling.wbt")]
    t0 = time.time()
    log = open(os.path.join(outdir, "webots.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=(os.name == "posix"))
    result = None
    while time.time() - t0 < timeout:
        time.sleep(3)
        text = open(os.path.join(outdir, "webots.log"), errors="replace").read()
        m = re.search(r"(Red is KO\. Blue wins!|Blue is KO\. Red wins!|Red wins coverage: [\d.e-]+ > [\d.e-]+|"
                      r"Blue wins coverage: [\d.e-]+ >= [\d.e-]+)", text)
        if m:
            result = m.group(1)
            time.sleep(1)
            break
        if proc.poll() is not None:
            break
    if show and result:
        time.sleep(5)  # let the audience see the result on screen
    stop(proc)
    log.close()
    return result, round(time.time() - t0)


def summarize(result, outdir):
    winner = None if result is None else ("us" if ("Red wins" in result) else "opponent")
    cov = re.findall(r"\d+\.\d+(?:e-?\d+)?", result or "")
    track = os.path.join(outdir, "positions.csv")
    length = None
    if os.path.exists(track):
        rows = open(track).read().strip().splitlines()[1:]
        length = float(rows[-1].split(",")[0]) if rows else None
    return {"result": result, "winner": winner, "ko": bool(result and "KO" in result),
            "coverage": [float(c) for c in cov] if cov else None, "game_seconds": length}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrestling", required=True)
    ap.add_argument("--opponents-dir", required=True)
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--games", type=int, default=3, help="games per opponent")
    ap.add_argument("--coach", default="attack hard and push him out")
    ap.add_argument("--weights", default=None, help="weights folder to use instead of the packaged one")
    ap.add_argument("--epsilon", type=float, default=0.0, help="random-action rate (data collection only)")
    ap.add_argument("--try-actions", default=None, help='JSON {"opp|dist|me|edge": [actions]}: targeted exploration')
    ap.add_argument("--edge", default="camera", choices=["camera", "off"], help="off = old behaviour (edge always safe)")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "sumo_league"))
    ap.add_argument("--timeout", type=int, default=1500, help="wall-clock seconds per game")
    ap.add_argument("--show", action="store_true", help="live demo: open the Webots window, real time")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = {"TINYLM_EPSILON": str(a.epsilon), "TINYLM_EDGE": a.edge}
    if a.try_actions:
        env["TINYLM_TRY"] = a.try_actions
    if a.weights:
        env["TINYLM_WEIGHTS"] = os.path.abspath(a.weights)
    summary_path = os.path.join(a.out, "league.json")
    games = json.load(open(summary_path))["games"] if os.path.exists(summary_path) else []
    for name in a.opponents.split(","):
        done = len([g for g in games if g["opponent"] == name])
        for k in range(done, a.games):
            outdir = os.path.join(a.out, f"{name}_{k + 1}")
            shutil.rmtree(outdir, ignore_errors=True)
            os.makedirs(outdir)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                world = prepare(a.wrestling, os.path.join(a.opponents_dir, f"wrestling-{name}"), tmp, a.coach)
                result, wall = play(world, outdir, env, a.timeout, a.show)
            g = {"opponent": name, "game": k + 1, **summarize(result, outdir), "wall_seconds": wall,
                 "coach": a.coach, "epsilon": a.epsilon, "edge": a.edge, "weights": a.weights or "packaged"}
            json.dump(g, open(os.path.join(outdir, "result.json"), "w"), indent=1)
            if g["result"]:  # keep the Webots log only when the game failed
                os.remove(os.path.join(outdir, "webots.log"))
            games.append(g)
            json.dump({"games": games}, open(summary_path, "w"), indent=1)
            print(f"{name} game {k + 1}: {g['result']}  ({wall}s)", flush=True)
    wins = sum(g["winner"] == "us" for g in games)
    print(f"total: {wins}/{len(games)} wins")


if __name__ == "__main__":
    sys.exit(main())

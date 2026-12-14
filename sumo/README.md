# Sumo / humanoid wrestling with a tiny LM

Target competition: **Humanoid Robot Wrestling** on webots.cloud
(<https://github.com/cyberbotics/wrestling>). Two NAO robots fight in a ring.
A robot loses if its head stays low for 10 s (knock-out); after 3 min the robot that covered more
of the ring wins.

## Our idea
The tiny LM is the **strategy brain**, the motion files are the **muscles**.

1. A coach sentence (`coach.txt`, English or Turkish) -> style: `aggressive`, `defensive`, `explore`, `balanced`.
2. Each time a motion ends, sensors -> state string, e.g. `sty=agg opp=center dist=near me=up edge=safe t=mid`.
3. Tiny LM -> one of 8 actions -> NAO motion file.

The LM learned the policy from a rule "teacher" (knowledge distillation). It agrees with the teacher on
all 576 possible states (see `eval/results.json`). Next step: record games and retrain on the moves that won.

## How to enter
1. Click "Use this template" on <https://github.com/cyberbotics/wrestling> to make your own repo.
2. In this repo run `scripts/package_sumo.sh`.
3. Copy everything in `sumo/participant/` into `controllers/participant/` of your fork.
4. Add `RUN pip3 install numpy` to `controllers/Dockerfile` if numpy is missing.
5. Edit `participant.json` (name, country), push to `main`. GitHub Actions plays a test game.

## Tested in real Webots
`scripts/run_sumo_match.sh <wrestling-repo> "<coach sentence>"` plays one game headless in the official world
(Webots R2023b, the competition's own referee and example opponent). We played one game per style
(aggressive, defensive, explore, balanced): 4 wins by knock-out. The example opponent only waves, so this
shows the controller runs end to end, not that it is strong. Results: `eval/sumo_webots_games.json`.

The first test showed the competition NAO has **no inertial unit**, so fall detection did nothing.
It now uses the accelerometer (same thresholds as the competition's `fall_detection.py`), and the robot gets up.

## Known limits
- Opponent detection is a simple colour-blob heuristic from the top camera.
- Edge detection needs a GPS, and the competition NAO has none, so the robot always thinks it is safe.
- `RING_RADIUS` must be checked in the competition world.
- Not yet scored in the official competition runner (GitHub Actions on webots.cloud), only locally.

# Sumo / humanoid wrestling with a tiny LM

Competition: **Humanoid Robot Wrestling** on webots.cloud (<https://github.com/cyberbotics/wrestling>).
Two NAO robots fight in a ring. A robot loses if it stays down for 10 s (knock-out); after 3 min the robot that
covered more of the ring wins.

## How it works
The tiny LM is the **strategy brain**, the motion files are the **muscles**.

1. A coach sentence (`coach.txt`, English or Turkish) → style: `aggressive`, `defensive`, `explore`, `balanced`.
2. Each time a motion ends, the sensors become a state string, e.g. `sty=agg opp=center dist=near me=up edge=safe t=mid`:
   - `opp`, `dist`: opponent blob in the top camera (left / center / right / none; near / mid / far),
   - `me`: fallen or up (accelerometer; the competition NAO has no inertial unit),
   - `edge`: **bottom camera**. The ring is cream, its border a red band, outside brown parquet. If more than 18 %
     of the lower half of the image is band or parquet, the edge is less than one step ahead → `near`.
     (Uses a GPS instead if the robot has one; `TINYLM_EDGE=off` gives the old "always safe" for comparison.)
   - `t`: early / mid / late in the match.
3. The tiny LM answers one of 8 actions, which plays a NAO motion file.
4. If the robot is knocked down in the middle of a step, the step is stopped after 0.5 s and the LM is asked again
   (it answers `get_up`), so the knock-out clock does not run while a walking motion finishes. If it lies on its
   side, it first pushes with one arm to roll onto its back (as the competition's own `fall_detection.py`).

## Learning from games
The first policy was copied from a rule teacher. `scripts/run_sumo_league.py` plays real games and logs every
decision plus the referee's positions; `python -m tinyllm.sumo_learn eval/sumo_explore/*` scores what each decision
caused and changes a label only when another action was clearly better. From 174 games one situation changed
(opponent on the right, far, we are up: `push` instead of `turn_right`), see `eval/sumo_learned_labels.json`.

## Play against the official opponents
```bash
git clone https://github.com/cyberbotics/wrestling
mkdir opponents && cd opponents
for n in alice bob charlie david eve fatima; do git clone https://github.com/cyberbotics/wrestling-$n; done
cd ..
pip install numpy opencv-python scipy ahrs
python scripts/run_sumo_league.py --wrestling wrestling --opponents-dir opponents --games 3 --out my_league
python scripts/run_sumo_league.py --wrestling wrestling --opponents-dir opponents --opponents eve --games 1 --show   # watch one game
```
Needs Webots R2023b (set `WEBOTS_HOME` if it is not in the default place). Results of our runs: `eval/sumo_league/`.

## How to enter the competition
1. Click "Use this template" on <https://github.com/cyberbotics/wrestling> to make your own repo.
2. In this repo run `scripts/package_sumo.sh`.
3. Copy everything in `sumo/participant/` into `controllers/participant/` of your repo.
4. Add `RUN pip3 install numpy` to `controllers/Dockerfile` if numpy is missing (`sumo/Dockerfile.snippet`).
5. Edit `participant.json` (name, country), push to `main`. GitHub Actions plays a test game.

## Known limits
- Opponent detection is a simple colour-blob heuristic from the top camera.
- Only one situation was changed by learning; more games would give enough data for more.
- Played locally in the official world with the official referee, not yet on the webots.cloud runner.

---
title: "Tiny LM robot pilots: a 230K-parameter language model as the brain of a maze drone and a sumo robot"
author:
  - Qunoo A K Taweel (23291712)
  - Zeynep Arican (24290319)
date: "Software for AI, second assignment, December 2026"
---

# 1. Task

The task is to use a language model from the course list as the **main brain** of a robot, for one of two tasks: robot **wrestling (sumo)** in the webots.cloud Humanoid Robot Wrestling competition (two NAO robots in a ring; a robot loses if it stays down for 10 s, otherwise the robot that covered more of the ring wins after 3 minutes), or a **drone that finds its way through a maze** in the course simulator, **ArduPilot ArduCopter SITL with MAVProxy** (the course `ardu-sim` package), controlled from Python with the course starter code `kontrol.py`. We did both.

We had to use one of the small models from the course list (stories260K, BabyLM, OPUS-MT, Moonshine Micro, and others). All of them are built for very small hardware, so our goal was a **language model small enough for a microcontroller that still makes the robot's decisions**.

**Changes after the professor's review.** The first version only translated a sentence into a flight plan, the sumo model copied a rule table, the edge check needed a GPS the robot does not have, and the robot had only played a passive opponent. This version adds a maze task where the LM chooses every move (section 5), bottom-camera edge detection, games against the six official opponents, and learning from those games (section 6).

# 2. Idea

One tiny model, four jobs. The model decides; normal control code does the moving.

![Pipeline: sentence to tiny LM to command text to validator to robot](pipeline.png){width=100%}

| Job | Input | Output |
|---|---|---|
| M: maze move | `north open, east wall, south visited, west visited 3 times. goal 2 north 3 west` | `north` |
| S: sumo move | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |
| D: drone command | `fly a 20 meter square at 10 meters then land` | `takeoff 10;square 20;land` |
| C: sumo coach | `attack hard and push him out` | `aggressive` |

**Why a small command language and not JSON?** The model writes `square 2`, not `{"type":"shape","name":"square","size":2}`. Short outputs are much easier for a tiny model to learn. Python then turns the text into JSON and checks it.

**Safety.** In Turkish one suffix can flip the meaning: *in* means "land", *inme* means "do not land". The model learned both: `20 metre kare çiz sonra in` gives `square 20;land`, and `20 metre kare çiz sonra inme` gives `square 20;stay` (the drone keeps hovering). For anything the drone cannot or must not do (`iskeleye inince fotoğraf çek`, `drop the package`, `fly a 500 meter square`) the model answers `reject` and the drone does not take off. Every plan also goes through a validator: grammar plus limits (altitude 0.3 to 30 m, sizes and moves up to 50 m, inside the 150 m SITL geofence). A plan that breaks a limit is refused; a plan that is not valid text falls back to a regex parser, and then to "hover and land".

# 3. Model and data

- **Model:** Llama architecture with exactly the stories260K shape: 5 layers, dimension 64, 8 attention heads, 4 key/value heads, RoPE, SwiGLU, tied embeddings. With our 55-symbol character vocabulary it has **230,784 parameters** (stories260K has 260K because its vocabulary is 512 tokens). The code uses llama2.c parameter names, so `train.py --init stories260K.pt` fine-tunes the original checkpoint.
- **Data:** 80,000 synthetic examples from templates: 75% drone commands (35% of them in Turkish), 10% coach sentences, 15% sumo states. Numbers appear as digits, decimals with a comma, and words ("two and a half", "bir buçuk", "twenty", "yirmi"). Sizes go from 0.5 m (indoor) to 50 m (outdoor, like the 20 m legs at 10 m altitude in `kontrol.py`).
- **Maze and sumo learning (this version):** five more training runs (about 2.5 hours on the CPU) with the maze task in the mix (drone 40 %, coach 5 %, sumo 12 %, maze 43 %), situations from the LM's own maze runs (DAgger, about 15,000), and the sumo labels learned from games. The drone, safety and coach scores were checked after every run; a candidate that turned "250 metre ileri git" into `forward 25` was thrown away.
- **Training (first version):** 5,000 steps, batch 96, AdamW, cosine learning rate, loss only on the answer part. About 43 minutes on a 4-core laptop CPU. Then short fine-tunes (4,600 steps, about 27 minutes in total): the first added "do not land" (`stay`) and refusal (`reject`) examples; the second fixed a side effect of the first (`10 metre yükseklikte 20 metre kare çiz` was refused, because the refusal data had "large number + yükseklik") with normal height + shape examples, and added more coach paraphrases.
- **Running it:** we wrote the model again in pure NumPy for the drone script and the Webots controller and in JavaScript for the website, so no PyTorch is needed at run time. Outputs match PyTorch to within 1e-6.
- **Size:** 915 KB as float32, **225 KB as int8**. That fits easily in the 2 MB flash of the STM32 used in the TinyStories-260K-on-Cortex-M7 article.

# 4. Drone in ArduCopter SITL: sentence to flight

`ardupilot/llm_flight.py "fly a 20 meter square at 10 meters then land"` does four things:

1. The tiny LM turns the sentence into a plan (`takeoff 10;square 20;land`); the validator checks it.
2. The plan becomes a list of `kontrol.py` calls relative to where the drone is: `takeoff(10)`, `goto(north=20, east=0, altitude=10)`, `goto(north=20, east=-20, altitude=10)`, ... , `land()`. "Forward" is north and "left" is west. Long legs are split every 5 m, circle points closer than 2 m are merged, and the drone lands at the end for safety.
3. The course `kontrol.py` flies it unchanged (`set_mode("GUIDED")`, `arm`, `takeoff`, `goto`, `land`). ArduPilot's own position controller does the real control.
4. Every `LOCAL_POSITION_NED` message is logged to CSV, and `plot_flight.py` draws planned vs flown paths.

**When something goes wrong.** If the drone sends no position (simulator not running), the script stops before arming. If arming is refused, nothing takes off. If any step fails in the air (a waypoint is not reached, take-off is refused, the user presses Ctrl+C), the script lands the drone where it is and reports the error; if even the landing command fails, it says so and tells the user to take over in MAVProxy. These cases are tested with a fake `kontrol.py` in `tests/test_flight_failures.py`.

**Test in the real simulator.** We built ArduCopter SITL 4.6.3 from source on Linux and started it exactly like `Simulasyonu Baslat.bat` (same command line, the course `copter.parm`, MAVProxy on TCP 5760, scripts on UDP 14560). `ardupilot/evaluate_sitl.py` flew 10 handwritten sentences (3 in Turkish) one after another. A run counts as a success if the plan is exactly right, every `kontrol.py` step finished, and the drone stayed within 3 m of the leg it was flying.

| Sentence | Tiny LM plan | Time | Path error mean / max | Result |
|---|---|---:|---:|---|
| fly a 20 meter square at 10 meters then land | `takeoff 10;square 20;land` | 71 s | 0.15 / 0.81 m | **success** |
| take off to 10 meters, go forward 20 meters, then right 20 meters and land | `takeoff 10;forward 20;right 20;land` | 52 s | 0.13 / 0.79 m | **success** |
| draw a triangle with side 25 meters at 8 meters height and then land | `takeoff 8;triangle 25;land` | 65 s | 0.13 / 0.84 m | **success** |
| fly a circle with radius 10 m at 12 meters then land | `takeoff 12;circle 10;land` | 75 s | 0.22 / 0.85 m | **success** |
| fly a 30 by 10 rectangle at 15 m and land | `takeoff 15;rect 30 10;land` | 78 s | 0.14 / 0.83 m | **success** |
| 10 metre yükseklikte 20 metre kare çiz sonra in | `takeoff 10;square 20;land` | 72 s | 0.14 / 0.82 m | **success** |
| 15 metre yüksekliğe kalk, 30 metre ileri git ve sonra iniş yap | `takeoff 15;forward 30;land` | 53 s | 0.09 / 0.82 m | **success** |
| kenarı 15 metre olan üçgen yap ardından yere in | `triangle 15;land` | 55 s | 0.13 / 0.82 m | **success** |
| go to x 20 y -20 at 10 meters, hover for 3 seconds then land | `takeoff 10;goto 20 -20;hover 3;land` | 49 s | 0.11 / 0.82 m | **success** |
| take off to 5 meters, fly a 10 meter square twice, then land | `takeoff 5;square 10 x2;land` | 60 s | 0.21 / 0.84 m | **success** |

We also flew the negation case: `10 metre yükseklikte 20 metre kare çiz sonra inme` flew the square and stayed hovering at 10 m, and `iskeleye inince fotoğraf çek` was refused without taking off.

**10 of 10 flights succeeded.** Mean distance from the planned path was 0.14 m. The largest errors are at corners: `kontrol.goto` counts a point as reached within 1 m, so the next leg starts before the corner.

![Six of the SITL flights, top view in metres: planned (dashed) and flown (solid)](sitl_paths.png){width=100%}

# 5. Drone in a maze: the LM chooses every move

The maze is virtual, because SITL has no obstacles: walls are line segments on the ground and cells are 10 m wide. The drone **does not know the walls**. In every cell, `ardupilot/maze_flight.py` reads the drone's real position from SITL and casts four rays from it to the nearest wall (simulated range sensors; a direction is open if the wall is more than 0.75 cell away). This becomes one sentence: what is open, how often each neighbour cell was already visited (the drone's own memory), and where the exit is, like a GPS waypoint. For example: `north open, east wall, south visited, west visited 3 times. goal 2 north 3 west`. The tiny LM answers `north`, `east`, `south` or `west`, and `kontrol.goto()` flies to the centre of that cell. At the exit the drone lands.

Two things are outside the model. A **safety check** refuses a move into a wall (or an answer that is not a direction) and takes the least visited open way instead; every refusal is counted. And if the drone is in **exactly the same situation again**, the direction is drawn from the LM's own probabilities instead of always its top answer, like sampling in a chatbot, so it cannot circle forever. If it needs more than 4 x cells moves, it lands where it is.

**Training.** The labels come from a teacher that knows the whole maze and gives the first move of a shortest path (only during training). Training only on the teacher's good paths was not enough: the model never saw the situations that its own mistakes create, and it circled. So we let the LM fly 1,800 training mazes and added every situation it got into, with the teacher's answer (DAgger). Solved test mazes went from 64 % (first maze model) to 68 % (visit counts as numbers), 69 % (first DAgger round) and 75 % (second round), and to 84 % with sampling in repeated situations. Training and test mazes use different random seeds (0 to 99,999 and 500,000 to 500,199); a check confirms no test maze appears in training.

**200 unseen test mazes** (5 to 8 cells a side), same information for every brain:

| Brain | Exit reached | Moves / shortest (median) | Shortest path found |
|---|---:|---:|---:|
| **Tiny LM (ours)** | 168 / 200 | 1.276 | 65 |
| Tiny LM, always its top answer | 150 / 200 | 1.191 | 65 |
| Hand-written rule: least visited, then towards the exit | 200 / 200 | 1.229 | 82 |
| Right-hand wall follower | 180 / 200 | 1.5 | 43 |
| Random open way | 64 / 200 | 6.9 | 0 |

The LM beats the wall follower and random moves, but not the hand-written rule, which always finds the exit. When the LM finds the exit, it usually takes a shorter path than the rule (median 1.28 x the shortest path against 1.23 x for the rule; it found the exact shortest path in 65 mazes); when it fails, it circles in one area until the move budget is used.

**In the course simulator.** Three test mazes (5 x 5, 6 x 6 and 8 x 8 cells) were flown in ArduCopter SITL 4.6.3 with the course `copter.parm` and `kontrol.py`, five flights each:

| Test maze | Size | Shortest path | Flights reaching the exit | Moves (each flight) | Flight time (mean) | Closest to a wall | Refused by safety check |
|---|---|---:|---:|---|---:|---:|---:|
| 1 | 5 x 5 | 11 | 5 / 5 | 13, 13, 13, 13, 13 | 85 s | 4.5 m | 0 |
| 2 | 6 x 6 | 14 | 5 / 5 | 20, 20, 20, 20, 20 | 114 s | 4.5 m | 0 |
| 3 | 8 x 8 | 14 | 5 / 5 | 162, 158, 216, 138, 86 | 673 s | 4.5 m | 0 |

The LM needed about 116 ms per decision during the flights (simulator running on the same CPU). On mazes 1 and 2 the LM takes the same route every time (13 and 20 moves). On maze 3 it always got out, but circled first: it met the same situation again and again, and the sampling eventually took it out.

![The three test mazes flown in ArduCopter SITL: walls, start, exit and the flown path (one flight each)](maze_flights.png){width=100%}

# 6. Sumo: the LM picks every move

Every time a NAO motion ends, the robot describes its situation: where the opponent is in the top camera (left, centre, right, none) and how big it looks (near, mid, far), whether it has fallen (accelerometer: the competition NAO has no inertial unit), whether the ring edge is right in front of its feet, and the match time. The tiny LM picks one of 8 actions: `get_up`, `back_to_center`, `push`, `advance`, `turn_left`, `turn_right`, `search`, `explore`. Each action plays a NAO motion file. A coach sentence sets the style.

**The ring edge.** The competition NAO has no GPS, so the first version always thought it was safe. Now the bottom camera looks at the floor just in front of the feet: the ring is cream, its border is a red band and outside is brown parquet. If more than 18 % of the lower half of the image is band or parquet, the edge is less than one step (about 0.45 m) ahead, the state says `edge=near`, and the LM answers `back_to_center` (a step back), unless the opponent is right in front of us; then it keeps pushing. The threshold was set on real images from a Webots game. In the first round (one game per opponent, first model) the robot won **6 of 6 with the edge camera and 5 of 6 without it**; the lost game was against David, where it walked out of the ring.

**Falls.** If the robot is knocked down in the middle of a step, the step is now stopped after 0.5 s and the LM is asked again (it answers `get_up`). Before, the knock-out clock kept running until the walking motion ended, which lost games against Alice and David in the first final league (14 of 18 won). If the robot lies on its side, it first pushes with one arm to roll onto its back, as the competition's own fall detection does.

**Against the six official opponents.** `scripts/run_sumo_league.py` copies the official wrestling world, puts our controller in the red robot and an official opponent (Alice, Bob, Charlie, David, Eve, Fatima) in the blue one, and runs Webots R2023b headless with the official referee. It also adds a few lines to a copy of the referee so that it logs both robots' positions every 0.1 s (the robots never see this). Final model, 3 games per opponent, coach "attack hard and push him out":

| Opponent | Final model (with fall fix) | Mean game length | Before the fall fix |
|---|:---:|---:|:---:|
| Alice | W W W | 33 s | W W L |
| Bob | W W W | 41 s | W W W |
| Charlie | W W W | 24 s | W W W |
| David | W W W | 42 s | W L W |
| Eve | W W W | 52 s | W W W |
| Fatima | W L W | 37 s | L W L |
| **Total** | **17 / 18** | | 14 / 18 |

All games ended by knock-out (W = the opponent stayed down for 10 s). In the 18 final games the edge camera saw the border 46 times: the LM stepped back 39 times, pushed 3 times (opponent right in front) and got up 4 times. The one loss (Fatima, game 2): our robot was knocked down and three get-up motions in a row failed. These example robots are simple demo controllers, and 3 games each is a small sample.

**Learning from the games.** We played 174 games, with some random moves to try alternatives, and logged every decision. For each decision, the referee's positions show what happened during the next three decisions: opponent knocked down +1, we were knocked down -1, near the border -0.5, new area of the ring covered +0.5 (discount 0.7). A situation's label is changed only if another action was clearly better: at least 6 tries, and a mean better by 0.25 plus its standard error. One situation passed: *opponent on the right, far, we are standing*. There `push` (mean 1.09 in 17 tries) clearly beat the table's `turn_right` (0.38 in 68 tries), because the turn often lost sight of the opponent. The model was retrained with this label and now follows it in all 6 states of that situation (it agrees with the old table on 99.0 % of the 576 states). Everything else that was tried did not beat the table clearly enough, so the rest stays as the teacher said. This is the method we propose for the competition: keep playing, keep relabelling.

# 7. Plan accuracy

| Test set | Commands | Tiny LM exact | Regex rules exact | Tiny LM valid |
|---|---:|---:|---:|---:|
| synthetic EN | 318 | **100%** | 25% | 100% |
| synthetic TR | 182 | **100%** | 4% | 100% |
| handwritten EN | 24 | **92%** | 67% | 100% |
| handwritten TR | 16 | **100%** | 0% | 100% |
| handwritten, unseen only | 39 | **95%** | 41% | 100% |
| handwritten outdoor (ArduPilot scale) | 29 | **100%** | 34% | 100% |
| handwritten safety (negation, refuse) | 44 | **98%** | 9% | 100% |

- Coach sentences we wrote ourselves: **81%** correct (37 sentences).
- Sumo: the tiny LM agrees with the teacher on **99.0%** of all 576 possible states; the other states are the 6 it learned from games.
- Speed: **42.2 ms** median per drone command in Python/NumPy on a laptop CPU.

*Exact* means the whole plan is correct. The synthetic test commands come from a different random seed, and any command that also appears in the training data was removed. The **handwritten** sets were written by us and include phrasings the templates never produced, so they are the honest test. 1 of the 40 handwritten commands happen to be identical to a training sentence, so the "unseen only" row shows the other 39 only. The safety row has 44 sentences with *in* / *inme*, "do not land" and commands that must be refused. The outdoor row has 29 commands with 5 to 50 m distances (the 10 flown in SITL plus 19 more). The regex rules work for plain English with digits but miss number words and Turkish, while the tiny LM handles both. The tiny LM's mistakes on the handwritten set: "fly a square with 2 meter sides" gave `square 2 x2` instead of `square 2`; "go up two meters then come back down two meters" gave `up 2;back 2;land` instead of `up 2;down 2`. It comes from a phrasing the training templates never contained ("come back down").

# 8. Limits and next steps

- The SITL test uses ArduCopter 4.6.3 built on Linux; the course package downloads the Windows build of the stable channel. The command line, parameters and starter code are the same.
- `kontrol.goto` stops 1 m before each point, so shapes smaller than about 3 m are rough. `takeoff` also returns 1 m below the target height.
- Coach sentences reach 81% (37 sentences); unusual phrasings like "kendini koru" still fail. "deliver this package to my friend" is not refused yet.
- Maze: the LM solves 84 % of unseen mazes, the hand-written rule 100 %. On test maze 3 it always reached the exit but needed far more moves than the shortest path. The walls and range sensors are simulated, because SITL has no obstacles.
- Sumo: only one situation was changed by learning; more games would give enough data for more. The opponent detection is a colour-blob heuristic, and the games ran locally with the official world and referee, not on the webots.cloud runner.
- Training data is template-based, so unusual phrasings can fail. More paraphrases (for example from Tatoeba sentence pairs) and the OPUS-MT translation step (`tinyllm/translate.py`) would help.
- Next: Moonshine Micro for voice commands, BabyLM as a larger comparison model, and running the int8 model on a simulated ESP32 or STM32 in Wokwi or Mokxi.

**Code, weights and website:** github.com/Qanoo-Taweel/webots-tinyllm-robots

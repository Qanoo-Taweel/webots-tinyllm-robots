---
title: "Tiny LM robot pilots: a 230K-parameter language model that plans drone paths and sumo moves"
author:
  - Qunoo A K Taweel (23291712)
  - Zeynep Arican (24290319)
date: "Software for AI, second assignment, December 2026"
---

# 1. Task

The assignment has two parts:

1. **Drone:** make a drone follow a path, using a language model, in the course simulator: **ArduPilot ArduCopter SITL with MAVProxy** (the course `ardu-sim` package, started with `Simulasyonu Baslat.bat`), controlled from Python with the course starter code `kontrol.py` (pymavlink, `udpin:127.0.0.1:14560`).
2. **Sumo:** propose an idea for the humanoid **sumo-style wrestling** competition on webots.cloud (two NAO robots in a ring; a robot loses if it stays down for 10 s, otherwise the robot that covered more of the ring wins after 3 minutes).

We had to use one of the small models from the course list (stories260K, BabyLM, OPUS-MT, Moonshine Micro, and others). All of them are built for very small hardware, so our goal was a **language model small enough for a microcontroller that is still useful in the robot loop**.

The drone part is built directly on the course starter code: our script imports `kontrol.py` unchanged and only decides *where* to fly. (An earlier Webots Mavic 2 Pro controller is still in the repository as an alternative; only the low-level controller is simulator-specific.)

# 2. Idea

One tiny model, three jobs. The model only *plans*. Normal control code does the moving.

![Pipeline: sentence to tiny LM to command text to validator to robot](pipeline.png){width=100%}

| Job | Input | Output |
|---|---|---|
| D: drone command | `fly a 20 meter square at 10 meters then land` | `takeoff 10;square 20;land` |
| C: sumo coach | `attack hard and push him out` | `aggressive` |
| S: sumo state | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |

**Why a small command language and not JSON?** The model writes `square 2`, not `{"type":"shape","name":"square","size":2}`. Short outputs are much easier for a tiny model to learn. Python then turns the text into JSON and checks it.

**Safety.** In Turkish one suffix can flip the meaning: *in* means "land", *inme* means "do not land". The model learned both: `20 metre kare çiz sonra in` gives `square 20;land`, and `20 metre kare çiz sonra inme` gives `square 20;stay` (the drone keeps hovering). For anything the drone cannot or must not do (`iskeleye inince fotoğraf çek`, `drop the package`, `fly a 500 meter square`) the model answers `reject` and the drone does not take off. Every plan also goes through a validator: grammar plus limits (altitude 0.3 to 30 m, sizes and moves up to 50 m, inside the 150 m SITL geofence). A plan that breaks a limit is refused; a plan that is not valid text falls back to a regex parser, and then to "hover and land".

# 3. Model and data

- **Model:** Llama architecture with exactly the stories260K shape: 5 layers, dimension 64, 8 attention heads, 4 key/value heads, RoPE, SwiGLU, tied embeddings. With our 55-symbol character vocabulary it has **230,784 parameters** (stories260K has 260K because its vocabulary is 512 tokens). The code uses llama2.c parameter names, so `train.py --init stories260K.pt` fine-tunes the original checkpoint.
- **Data:** 80,000 synthetic examples from templates: 75% drone commands (35% of them in Turkish), 10% coach sentences, 15% sumo states. Numbers appear as digits, decimals with a comma, and words ("two and a half", "bir buçuk", "twenty", "yirmi"). Sizes go from 0.5 m (indoor) to 50 m (outdoor, like the 20 m legs at 10 m altitude in `kontrol.py`).
- **Training:** 5,000 steps, batch 96, AdamW, cosine learning rate, loss only on the answer part. About 43 minutes on a 4-core laptop CPU. Then short fine-tunes (4,600 steps, about 27 minutes in total): the first added "do not land" (`stay`) and refusal (`reject`) examples; the second fixed a side effect of the first (`10 metre yükseklikte 20 metre kare çiz` was refused, because the refusal data had "large number + yükseklik") with normal height + shape examples, and added more coach paraphrases.
- **Running it:** we wrote the model again in pure NumPy for the drone script and the Webots controller and in JavaScript for the website, so no PyTorch is needed at run time. Outputs match PyTorch to within 1e-6.
- **Size:** 915 KB as float32, **225 KB as int8**. That fits easily in the 2 MB flash of the STM32 used in the TinyStories-260K-on-Cortex-M7 article.

# 4. Drone in ArduCopter SITL (course starter code)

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

# 5. Sumo controller (wrestling competition)

Every time a NAO motion ends, the robot describes its situation: where the opponent is in the camera (left, centre, right, none) and how big it looks (near, mid, far), whether it has fallen (accelerometer: the competition NAO has no inertial unit, which our first Webots test revealed), whether it is near the ring edge (GPS, if available), and the match time. The tiny LM picks one of 8 actions: `get_up`, `back_to_center`, `push`, `advance`, `turn_left`, `turn_right`, `search`, `explore`. Each action plays a NAO motion file.

The policy was learned from a rule "teacher" (knowledge distillation). The teacher encodes the competition rules: get up first (to avoid the 10-second knock-out), never fight at the edge unless we are pushing, and explore late in the match because coverage decides a time-out. The coach sentence changes the style. **Our proposal for the competition** is to keep this structure and replace the teacher with real game results: record many games against the example robots, label the actions that led to a win, and retrain the same tiny model. It is fast enough (31.5 ms per decision) for the competition's 3-CPU limit and uses no GPU.

**Test in real Webots.** We played the official wrestling world headless in Webots R2023b with its own referee and example opponent (`scripts/run_sumo_match.sh`), one game per coach style (aggressive, defensive, explore, balanced). Our robot won all 4 by knock-out. The example opponent only waves and does not fight back, and in a control game with two waving robots one fell by itself, so this shows the controller works end to end (camera, fall detection, get-up, LM decisions), not that it is strong.

# 6. Results

| Test set | Commands | Tiny LM exact | Regex rules exact | Tiny LM valid |
|---|---:|---:|---:|---:|
| synthetic EN | 309 | **100%** | 25% | 100% |
| synthetic TR | 191 | **100%** | 4% | 100% |
| handwritten EN | 24 | **96%** | 67% | 100% |
| handwritten TR | 16 | **100%** | 0% | 100% |
| handwritten, unseen only | 39 | **97%** | 41% | 100% |
| handwritten outdoor (ArduPilot scale) | 29 | **100%** | 34% | 100% |
| handwritten safety (negation, refuse) | 44 | **98%** | 9% | 100% |

- Coach sentences we wrote ourselves: **81%** correct (37 sentences).
- Sumo: the tiny LM agrees with the teacher on **100.0%** of all 576 possible states.
- Speed: **32.9 ms** median per drone command in Python/NumPy on a laptop CPU.

*Exact* means the whole plan is correct. The synthetic test commands come from a different random seed, and any command that also appears in the training data was removed. The **handwritten** sets were written by us and include phrasings the templates never produced, so they are the honest test. 1 of the 40 handwritten commands happen to be identical to a training sentence, so the "unseen only" row shows the other 39 only. The safety row has 44 sentences with *in* / *inme*, "do not land" and commands that must be refused. The outdoor row has 29 commands with 5 to 50 m distances (the 10 flown in SITL plus 19 more). The regex rules work for plain English with digits but miss number words and Turkish, while the tiny LM handles both. The tiny LM's mistakes on the handwritten set: "go up two meters then come back down two meters" gave `up 2;back 2` instead of `up 2;down 2`. It comes from a phrasing the training templates never contained ("come back down").

# 7. Limits and next steps

- The SITL test uses ArduCopter 4.6.3 built on Linux; the course package downloads the Windows build of the stable channel. The command line, parameters and starter code are the same.
- `kontrol.goto` stops 1 m before each point, so shapes smaller than about 3 m are rough. `takeoff` also returns 1 m below the target height.
- Coach sentences reach 81% (37 sentences); unusual phrasings like "kendini koru" still fail. "deliver this package to my friend" is not refused yet.
- The sumo vision is a simple colour-blob heuristic, edge detection needs a GPS (the competition NAO has none), and the robot has only played the example opponent locally.
- Training data is template-based, so unusual phrasings can fail. More paraphrases (for example from Tatoeba sentence pairs) and the OPUS-MT translation step (`tinyllm/translate.py`) would help.
- Next: Moonshine Micro for voice commands, BabyLM as a larger comparison model, and running the int8 model on a simulated ESP32 or STM32 in Wokwi or Mokxi.

**Code, weights and website:** github.com/Qanoo-Taweel/webots-tinyllm-robots

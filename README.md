# Tiny LM robot pilots

**Qunoo A K Taweel (23291712) · Zeynep Arican (24290319)**

[![tests](https://github.com/Qanoo-Taweel/webots-tinyllm-robots/actions/workflows/tests.yml/badge.svg)](https://github.com/Qanoo-Taweel/webots-tinyllm-robots/actions/workflows/tests.yml)

A **230K-parameter language model** (the Llama shape of Karpathy's *stories260K*) is the main brain of two robots:

- **Drone in a maze (ArduCopter SITL):** in every cell the drone describes what its range sensors see in one
  sentence, and the tiny LM decides where to go next: `north`, `east`, `south` or `west`. It finds the exit of
  **168 of 200 mazes it has never seen**, and flew three test mazes in the course simulator with the course `kontrol.py`.
- **Sumo / humanoid wrestling (Webots):** every time a motion ends, the NAO robot describes the situation and the
  tiny LM picks its next move. It sees the ring edge with its bottom camera, played **18 games against the six official
  opponents (won 17)**, and some of its moves were changed by what it learned from 174 real games.

The same model also turns a spoken-style sentence (English or Turkish) into a flight plan.

![Demo: the tiny LM plans a 20 m square, the course kontrol.py flies it in ArduCopter SITL](docs/img/demo_flight.gif)

| | Link |
|---|---|
| Report (PDF) | [`report/report.pdf`](report/report.pdf) |
| Website with live in-browser demos (maze, flight plans, sumo) | <https://qanoo-taweel.github.io/webots-tinyllm-robots/> (or open [`docs/index.html`](docs/index.html)) |
| Maze results | [`eval/maze_results.json`](eval/maze_results.json) (200 mazes), SITL flights in [`eval/maze_sitl/`](eval/maze_sitl/) |
| Sumo games vs the official robots | [`eval/sumo_league/`](eval/sumo_league/) (every game: result, every LM decision, referee positions) |
| Plan accuracy | [`eval/results.json`](eval/results.json) |

---

## Contents

0. [What changed after the professor's review](#0-what-changed-after-the-professors-review)
1. [The task](#1-the-task)
2. [How the language model is used](#2-how-the-language-model-is-used)
3. [Drone: finding the way out of a maze](#3-drone-finding-the-way-out-of-a-maze)
4. [Sumo: wrestling the official opponents](#4-sumo-wrestling-the-official-opponents)
5. [Drone: sentence to flight plan](#5-drone-sentence-to-flight-plan)
6. [Safety and failure handling](#6-safety-and-failure-handling)
7. [Run it yourself](#7-run-it-yourself)
8. [Train and test](#8-train-and-test)
9. [Project structure](#9-project-structure)
10. [Limitations and honest notes](#10-limitations-and-honest-notes)
11. [Türkçe özet](#11-türkçe-özet)

---

## 0. What changed after the professor's review

| Feedback | What we did | Result |
|---|---|---|
| The drone has no path finding; the LM only translates a sentence | New **maze task**: the LM chooses every move from what the sensors see (`tinyllm/maze.py`, `ardupilot/maze_flight.py`) | 168 / 200 unseen mazes solved; 3 test mazes flown in SITL, the exit was reached in every flight |
| The sumo model only copies the 576-state rule table | Played **174 real Webots games** and learned from the referee's results which moves work (`tinyllm/sumo_learn.py`) | In 1 situation (6 of the 576 states) the LM now does something the table never said (`push` instead of `turn_right`) |
| No GPS, so the edge check always says "safe" | **Bottom-camera edge detection**: the ring border is a red band and outside is brown parquet | Calibrated on real Webots images; with it 6/6 wins, without it 5/6 (lost by walking out) |
| 4/4 wins only against a passive opponent | Game runner for the **six official opponents** Alice, Bob, Charlie, David, Eve, Fatima (`scripts/run_sumo_league.py`) | 17 of 18 games won (Alice 3/3, Bob 3/3, Charlie 3/3, David 3/3, Eve 3/3, Fatima 2/3) |
| Ring edge: what happens? | Edge seen → state says `edge=near` → the LM answers `back_to_center` (unless it is pushing the opponent out) | Tested with real camera frames (`tests/test_maze_and_sumo.py`) |
| Robot falls in the middle of a step | Fall detected for 0.5 s → the step is stopped and the LM is asked again (it answers `get_up`); side falls roll onto the back first | Fixes the losses where the knock-out clock ran while a walking motion was still playing |

## 1. The task

Use a language model from the course list as the **main brain** of a robot, for one of two tasks:
robot **wrestling (sumo)** in the webots.cloud [Humanoid Robot Wrestling](https://github.com/cyberbotics/wrestling)
competition, or a **drone that finds its way through a maze** in the course simulator
(ArduPilot **ArduCopter SITL + MAVProxy**, package [`ardu-sim`](https://github.com/savastakan/ardu-sim),
driven with the course starter code `kontrol.py`). We did both.

We chose **stories260K** (llama2.c), so the whole system has to work with a model small enough for a microcontroller.

## 2. How the language model is used

One tiny model, four jobs. A one-letter prefix tells it which:

| Job | Input | Model output |
|---|---|---|
| `m:` maze move | `north open, east wall, south visited, west visited 3 times. goal 2 north 3 west` | `north` |
| `s:` sumo move | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |
| `c:` sumo coach | `attack hard and push him out` | `aggressive` |
| `d:` drone command | `10 metre yükseklikte 20 metre kare çiz sonra in` | `takeoff 10;square 20;land` |
| `d:` impossible command | `iskeleye inince fotoğraf çek` | `reject` |

The LM decides; normal control code does the moving (ArduPilot's position controller for the drone, NAO motion
files for the wrestler). Every answer goes through a safety check before it reaches the robot (section 6).

| Model | |
|---|---|
| Architecture | Llama (RoPE, SwiGLU, RMSNorm, grouped-query attention), exactly the stories260K shape |
| Size | 5 layers, d = 64, 8 heads, 4 KV heads, **230,784 parameters** |
| Vocabulary | 55 characters (English + Turkish letters, digits, `;`, `>`) |
| File size | 915 KB float32, **225 KB int8** |
| Training data | synthetic examples (drone 40 %, coach 5 %, sumo 12 %, maze 43 % in the last runs) + situations from the LM's own maze runs (DAgger) + labels learned from Webots games |
| Training | about 43 min on a 4-core CPU for the first model, about 2.5 h more for the maze and sumo learning |
| Runtime | pure NumPy (drone, Webots) and JavaScript (website), no PyTorch needed; matches PyTorch to 1e-6 |

## 3. Drone: finding the way out of a maze

The maze is virtual (SITL has no obstacles): walls are line segments on the ground, cells are 10 m.
The drone **does not know the walls**. In every cell:

1. `maze_flight.py` reads the drone's real position from SITL,
2. four simulated range sensors cast a ray from that position to the nearest wall,
3. one sentence for the LM: what is open, how often each neighbour was visited, where the exit is (like a GPS waypoint),
4. the **tiny LM answers the direction**. If the drone is in exactly the same situation again, the direction is drawn
   from the LM's own probabilities, so it cannot circle forever,
5. safety check: a move into a wall is refused,
6. `kontrol.goto()` flies to the next cell centre. At the exit it lands; after 4 × cells moves it lands where it is.

**How it learned.** Labels come from a shortest-path teacher that sees the whole maze (only during training).
A model that only sees the teacher's good paths never learns to get out of its own loops, so we let the LM fly
1,800 training mazes itself and added every situation it got into, with the teacher's answer (DAgger).
Solved mazes went from 64 % → 68 % → 69 % → 75 % (top answer only) and 84 % with sampling in repeated situations.

**200 random test mazes** (5 to 8 cells a side, seeds never used in training):

| Brain (same information in every cell) | Exit reached | Moves / shortest (median) | Shortest path found |
|---|---:|---:|---:|
| **Tiny LM (ours)** | **168 / 200** | 1.276 | 65 |
| Tiny LM, always its top answer | 150 / 200 | 1.19 | 65 |
| Hand-written rule: least visited, then towards the exit | 200 / 200 | 1.23 | 82 |
| Right-hand wall follower | 180 / 200 | 1.50 | 43 |
| Random open way | 64 / 200 | 6.90 | 0 |

The LM beats the wall follower and random, but not the hand-written rule, which always finds the exit.
When the LM finds the exit it usually takes a short path; when it fails, it circles in one area.

**In the course simulator** (ArduCopter SITL 4.6.3, course `copter.parm`, `kontrol.py` unchanged):

![The three test mazes flown in ArduCopter SITL](docs/img/maze_flights.png)

| Test maze | Size | Shortest path | Flights reaching the exit | Moves (each flight) | Flight time (mean) | Closest to a wall | Refused by safety check |
|---|---|---:|---:|---|---:|---:|---:|
| 1 | 5 x 5 | 11 | 5 / 5 | 13, 13, 13, 13, 13 | 85 s | 4.5 m | 0 |
| 2 | 6 x 6 | 14 | 5 / 5 | 20, 20, 20, 20, 20 | 114 s | 4.5 m | 0 |
| 3 | 8 x 8 | 14 | 5 / 5 | 162, 158, 216, 138, 86 | 673 s | 4.5 m | 0 |

The LM needed about 116 ms per decision during the flights (simulator running on the same CPU). On mazes 1 and 2 the LM takes the same route every time (13 and 20 moves). On maze 3 it always got out, but circled first: it met the same situation again and again, and the sampling eventually took it out.

## 4. Sumo: wrestling the official opponents

Every time a NAO motion ends, the robot writes its situation as text: where the opponent is in the camera
(left, centre, right, none) and how big (near, mid, far), whether it has fallen (accelerometer), whether the
**ring edge** is right in front of its feet (bottom camera), and the match time. The tiny LM picks one of 8 actions
(`get_up`, `back_to_center`, `push`, `advance`, `turn_left`, `turn_right`, `search`, `explore`), and each action
plays a NAO motion file. A coach sentence (`coach.txt`) sets the style.

**What happens at the ring edge?** The competition NAO has no GPS. Its bottom camera looks at the floor just in
front of the feet: the ring is cream, its border a red band, outside brown parquet. If more than 18 % of the lower
half of the image is band or parquet, the state says `edge=near`, and the LM answers `back_to_center`
(a step backwards), unless the opponent is right in front of us, then it keeps pushing.
The threshold was set on real Webots images ([`eval/sumo_edge_calibration.json`](eval/sumo_edge_calibration.json)).

**Against the six official opponents** (Webots R2023b, the competition's own world and referee, headless,
`scripts/run_sumo_league.py`, 3 games each, coach "attack hard and push him out"):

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

Edge detection matters: with the first model, one game against each opponent, **6/6 wins with the edge camera and
5/6 without** (against David it walked out of the ring). Folders `eval/sumo_league/round1_*`.

**Learning from games, not only from the table.** The first model copied a rule teacher. We then played 174 games
(with some random moves to try alternatives) and logged every decision. The referee's positions show what each
decision caused in the next 3 decisions: opponent knocked down +1, we knocked down −1, near the border −0.5,
new ring area +0.5. A situation's label is changed only if another action was clearly better
(at least 6 tries, better by 0.25 plus its standard error). One situation passed:
*opponent on the right, far, we are standing*: `push` (mean 1.09, 17 tries) beats the table's `turn_right`
(0.38, 68 tries), because a turn there often lost the opponent. The model was retrained with that label and now
follows it in all 6 states ([`eval/sumo_learned_labels.json`](eval/sumo_learned_labels.json)). The rest of the table held up:
everything else that was tried did not beat it clearly enough.

To enter the real competition (official steps of <https://github.com/cyberbotics/wrestling>): use the template,
run `scripts/package_sumo.sh`, copy `sumo/participant/` into `controllers/participant/`, add numpy to the Dockerfile
(`sumo/Dockerfile.snippet`), and push. Details: [`sumo/README.md`](sumo/README.md).

## 5. Drone: sentence to flight plan

The first part of the project, still in use: a sentence becomes a validated plan that `kontrol.py` flies.

```
"10 metre yükseklikte 20 metre kare çiz sonra in"
        │  tiny LM (character level, about 40 ms on a laptop CPU)
"takeoff 10;square 20;land"
        │  validator (grammar + safety limits)  ── fails? → regex rules → "hover 3;land"
course kontrol.py: set_mode("GUIDED"), arm(), takeoff(10), goto(...), land()
```

**10 of 10 SITL flights succeeded** (3 in Turkish); mean distance from the planned path 0.14 m, worst 0.85 m.
Details: [`eval/sitl_results.json`](eval/sitl_results.json).

| Test set | Commands | Tiny LM exact | Regex rules exact |
|---|---:|---:|---:|
| synthetic English (unseen seed) | 318 | **100 %** | 25 % |
| synthetic Turkish (unseen seed) | 182 | **100 %** | 4 % |
| handwritten, not in training | 39 | **95 %** | 41 % |
| handwritten outdoor (5 to 50 m, ArduPilot scale) | 29 | **100 %** | 34 % |
| handwritten safety (`in` / `inme`, refusals) | 44 | **98 %** | 9 % |
| sumo coach sentences | 37 | 81 % | |

## 6. Safety and failure handling

| Situation | What happens | Checked in |
|---|---|---|
| Maze: LM answers a direction with a wall | refused, least visited open way instead, counted | `test_maze_and_sumo.py::test_move_into_wall_is_refused_and_replaced` |
| Maze: LM keeps circling | same situation again → direction drawn from the LM's probabilities; after 4 × cells moves the drone lands | `test_lm_probabilities_and_sampling_in_repeated_situations`, `test_budget_stops_a_looping_brain` |
| Maze: a `goto` fails in the air | failsafe landing where the drone is | `test_fly_maze_lands_if_goto_fails` |
| Sumo: ring edge in front of the feet | `edge=near` → `back_to_center` | `test_edge_feature_matches_the_webots_calibration_frames` |
| Sumo: fallen during a step | motion stopped after 0.5 s, LM asked again → `get_up` | league games |
| Sumo: LM writes an unknown action | the rule teacher's action is used | `CommandParser.sumo` |
| `sonra in` / `sonra inme` (one letter different!) | `land` / `stay` (keeps hovering) | `test_core.py::test_turkish_suffix_negation` |
| Command the drone cannot or must not do (`fotoğraf çek`, `ankaraya uç`) | `reject`, no take-off | `test_model_on_safety_sentences` |
| Plan breaks a limit (`fly a 500 meter square`) | refused by the validator, never "repaired" | `test_limits_are_refused` |
| Simulator not running, arming refused | stops before take-off | `tests/test_flight_failures.py` |
| Waypoint not reached, Ctrl+C, any error in the air | **failsafe landing**, clear error | same file |

Limits: altitude 0.3 to 30 m; shapes, moves and go-to points up to 50 m; hover up to 30 s; repeats 1 to 5.

## 7. Run it yourself

**No simulator (NumPy only):**

```bash
pip install numpy
python ardupilot/maze_flight.py --maze 2 --dry-run          # the LM walks test maze 2 and prints every decision
python -m tinyllm.cli "fly a 20 m circle at 10 m then land"
```

**Drone in the course simulator (Windows, `ardu-sim`):**

1. In the `ardu-sim` folder run `Kur.bat` once, then `Simulasyonu Baslat.bat`. Wait about 30 s for a GPS position.
2. Open `Betik Konsolu.bat` and type once: `python -m pip install numpy matplotlib`
3. Maze: `python C:\path\to\webots-tinyllm-robots\ardupilot\maze_flight.py --maze 2` (about 2 minutes).
   Then `python ...\ardupilot\plot_maze.py maze_logs\maze2_lm_01.json` draws walls and the flown path.
4. Sentence: `python ...\ardupilot\llm_flight.py "fly a 20 meter square at 10 meters then land"`.

Only one script can use port 14560 at a time. On Linux or macOS, build ArduCopter SITL from source and start it
with the same command line as `Simulasyonu Baslat.bat`.

**Sumo in Webots R2023b** (Windows, Linux or macOS):

```bash
git clone https://github.com/cyberbotics/wrestling
mkdir opponents && cd opponents
for n in alice bob charlie david eve fatima; do git clone https://github.com/cyberbotics/wrestling-$n; done
cd ..
pip install numpy opencv-python scipy ahrs          # numpy for us, the rest for the opponents
python scripts/run_sumo_league.py --wrestling wrestling --opponents-dir opponents --opponents eve --games 1 --show
```

`--show` opens the Webots window in real time; without it the games run fast and headless.
`--games 3` against all six reproduces the table in section 4.

## 8. Train and test

```bash
pip install -r requirements.txt
python -m pytest tests            # 122 tests (about 2 min, NumPy only): commands, safety, maze, edge camera, game learning, flight failures
python -m tinyllm.maze_eval       # 200 test mazes, all brains → eval/maze_results.json
python -m tinyllm.sumo_learn eval/sumo_explore/* --out eval/sumo_learned_labels.json
python -m tinyllm.train --help    # training and fine-tuning (--mix, --sumo-labels, --maze-extra)
python -m tinyllm.evaluate        # plan accuracy vs regex rules → eval/results.json
python scripts/build_report.py    # report.md / .docx / .pdf (needs pandoc and LibreOffice)
```

`train.py --init stories260K.pt --tokenizer tok512.model` fine-tunes Karpathy's original checkpoint instead.

## 9. Project structure

```
tinyllm/
  model.py        Llama model in PyTorch (llama2.c parameter names)
  data.py         synthetic training data for all four jobs + the sumo rule teacher
  maze.py         mazes, sensor sentence, teacher, baselines, LMPilot, safety check
  maze_eval.py    200 unseen mazes, LM vs baselines
  maze_dagger.py  situations from the LM's own maze runs (DAgger)
  sumo_learn.py   learn better sumo moves from logged Webots games
  runtime.py      NumPy inference + CommandParser (LM → validator → fallbacks)
  dsl.py          flight command language, safety limits, regex baseline
  train.py / export.py / evaluate.py / cli.py
ardupilot/        drone in ArduCopter SITL with the course kontrol.py (maze_flight.py, llm_flight.py, plots)
sumo/             wrestling participant controller (edge camera, fall handling) and competition files
scripts/          run_sumo_league.py (games vs official opponents), report and website builders
eval/             all results: mazes, SITL logs, sumo games (league, exploration), handwritten test sets
tests/            pytest suite (runs in GitHub Actions)
weights/          trained model (PyTorch, NumPy, int8) and full training log
report/  docs/    report (PDF, DOCX, Markdown) and website
webots/           earlier drone version for Webots (Mavic 2 Pro)
```

## 10. Limitations and honest notes

- **Maze:** the LM solves 84 % of unseen mazes; the hand-written rule solves 100 %. The LM's advantage is that it
  learned the behaviour from data and needs no hand-written logic, but it is not yet as reliable. On test maze 3 it
  reached the exit every time but needed far more moves than the shortest path (it circles before it gets out).
- **Maze walls are virtual** (SITL has no obstacles), and the range sensors are simulated from the real SITL position.
- **Sumo learning** changed only 1 situation. With 174 games most alternatives did not have enough tries to be
  clearly better; more games would allow more changes. The vision for the opponent is still a colour-blob detector.
- The sumo games ran locally in the official world with the official referee, not on the webots.cloud runner.
- Drone sentences: "go up two meters then come back down two meters" and "fly a square with 2 meter sides" are
  still wrong, and "deliver this package to my friend" is not refused. Coach sentences: 7 of 37 wrong.
- SITL tests used ArduCopter 4.6.3 built on Linux; the course package uses the Windows build with the same command line.

<sub>Parts of the code and text were written with help from an AI assistant (Claude); all design choices, tests and results were checked by us.</sub>

## 11. Türkçe özet

230 bin parametreli küçük bir dil modeli (stories260K ile aynı Llama yapısı) iki robotun ana beynidir.
**Labirent (drone, ArduCopter SITL):** drone duvarları bilmez; her hücrede sensörlerin gördüğünü tek bir cümleye
çevirir ve model `north / east / south / west` cevabını verir. Daha önce hiç görmediği 200 labirentin
168'inde çıkışı buldu; üç test labirenti dersin `kontrol.py` dosyasıyla SITL'de uçuruldu ve her uçuşta çıkışa ulaştı.
Duvara doğru bir cevap güvenlik kontrolü tarafından reddedilir; hamle bütçesi biterse drone olduğu yere iner.
**Güreş (sumo, Webots):** robot her hareketten sonra durumunu yazar, model bir sonraki hareketi seçer.
Ring kenarını alt kamerayla görür (kırmızı bant ve parke): kenar yakınsa model `back_to_center` der.
Altı resmi rakibe (Alice, Bob, Charlie, David, Eve, Fatima) karşı 18 maçın 17'ini kazandı.
174 gerçek maçtan öğrenerek bir durumda kural tablosundan farklı ve daha iyi bir hamle (`push`) seçiyor.
Aynı model Türkçe/İngilizce cümleyi uçuş planına da çevirir (`sonra in` → iner, `sonra inme` → havada kalır).

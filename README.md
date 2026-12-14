# Tiny LM robot pilots

**Qunoo A K Taweel (23291712) · Zeynep Arican (24290319)**
<sub>Some of the code and writing was done with help from Claude (AI assistant).</sub>

[![tests](https://github.com/Qanoo-Taweel/webots-tinyllm-robots/actions/workflows/tests.yml/badge.svg)](https://github.com/Qanoo-Taweel/webots-tinyllm-robots/actions/workflows/tests.yml)

A **230K-parameter language model** (the Llama shape of Karpathy's *stories260K*) turns a spoken-style sentence,
in English or Turkish, into a short robot plan. The plan flies a drone in the course **ArduCopter SITL** simulator
and drives a NAO robot in the webots.cloud **humanoid wrestling (sumo)** competition.

![Demo: the tiny LM plans a 20 m square, the course kontrol.py flies it in ArduCopter SITL](docs/img/demo_flight.gif)

*`python ardupilot/llm_flight.py "fly a 20 meter square at 10 meters then land"`: the tiny LM writes the plan
(grey, dashed), ArduCopter SITL flies it (blue).*

| | Link |
|---|---|
| Report (PDF) | [`report/report.pdf`](report/report.pdf) |
| Website with a live in-browser demo of the model | <https://qanoo-taweel.github.io/webots-tinyllm-robots/> (or open [`docs/index.html`](docs/index.html)) |
| SITL flight results | [`eval/sitl_results.json`](eval/sitl_results.json), flown paths in [`eval/sitl/`](eval/sitl/) |
| Accuracy results | [`eval/results.json`](eval/results.json) |

---

## Contents

1. [The task](#1-the-task)
2. [How the language model is used](#2-how-the-language-model-is-used)
3. [Results](#3-results)
4. [Safety and failure handling](#4-safety-and-failure-handling)
5. [Quick start (no simulator)](#5-quick-start-no-simulator)
6. [Fly the drone in the course simulator](#6-fly-the-drone-in-the-course-simulator-ardupilot-sitl)
7. [Run the sumo robot](#7-run-the-sumo-robot-webotscloud-wrestling)
8. [Train and test it yourself](#8-train-and-test-it-yourself)
9. [Project structure](#9-project-structure)
10. [Limitations and honest notes](#10-limitations-and-honest-notes)
11. [Türkçe özet](#11-türkçe-özet)

---

## 1. The task

1. **Drone:** make a drone follow a path using a language model, in the course simulator
   (ArduPilot **ArduCopter SITL + MAVProxy**, package [`ardu-sim`](https://github.com/savastakan/ardu-sim)),
   driven from Python with the course starter code `kontrol.py`.
2. **Sumo:** propose a controller for the webots.cloud
   [Humanoid Robot Wrestling](https://github.com/cyberbotics/wrestling) competition (two NAO robots in a ring).

One of the small models from the course list had to be used. We chose **stories260K** (llama2.c), so the whole
system has to work with a model small enough for a microcontroller.

## 2. How the language model is used

The model only **plans**. Normal control code does the moving.

![Pipeline: sentence → tiny LM → command text → validator → robot](report/pipeline.png)

```
"10 metre yükseklikte 20 metre kare çiz sonra in"
        │
        ▼  tiny LM (character level, 30 ms on a laptop CPU)
"takeoff 10;square 20;land"
        │
        ▼  validator (grammar + safety limits)  ── fails? → regex rules → "hover 3;land"
JSON plan → waypoints
        │
        ▼  course kontrol.py: set_mode("GUIDED"), arm(), takeoff(10), goto(...), land()
ArduCopter SITL autopilot flies the path
```

The same model does three jobs. A one-letter prefix tells it which:

| Job | Input | Model output |
|---|---|---|
| `d:` drone command | `fly a 20 meter square at 10 meters then land` | `takeoff 10;square 20;land` |
| `d:` drone command (Turkish) | `10 metre ileri git ama inme` | `forward 10;stay` |
| `d:` impossible command | `iskeleye inince fotoğraf çek` | `reject` |
| `c:` sumo coach | `attack hard and push him out` | `aggressive` |
| `s:` sumo state | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |

**Why a small command language and not JSON?** Short outputs are much easier for a tiny model to learn.
The model writes `square 20`; Python turns it into JSON and checks it ([`tinyllm/dsl.py`](tinyllm/dsl.py)).

| Model | |
|---|---|
| Architecture | Llama (RoPE, SwiGLU, RMSNorm, grouped-query attention), exactly the stories260K shape |
| Size | 5 layers, d = 64, 8 heads, 4 KV heads, **230,784 parameters** |
| Vocabulary | 55 characters (English + Turkish letters, digits, `;`, `>`) |
| File size | 915 KB float32, **225 KB int8** |
| Training data | 80,000 synthetic examples from templates (drone 75 %, 35 % of them Turkish; coach 10 %; sumo 15 %) |
| Training | about 43 min on a 4-core CPU, then a 10 min fine-tune for `stay` / `reject` |
| Runtime | pure NumPy (drone, Webots) and JavaScript (website), no PyTorch needed; matches PyTorch to 1e-6 |
| Original checkpoint | `python -m tinyllm.train --init stories260K.pt` fine-tunes Karpathy's checkpoint instead |

## 3. Results

**Drone in ArduCopter SITL: 10 of 10 flights succeeded** (3 of them in Turkish). Mean distance from the
planned path 0.14 m, worst 0.85 m (at corners, because `kontrol.goto` counts a point as reached within 1 m).

| Sentence | Tiny LM plan | Path error mean / max |
|---|---|---:|
| fly a 20 meter square at 10 meters then land | `takeoff 10;square 20;land` | 0.15 / 0.81 m |
| take off to 10 meters, go forward 20 meters, then right 20 meters and land | `takeoff 10;forward 20;right 20;land` | 0.13 / 0.79 m |
| draw a triangle with side 25 meters at 8 meters height and then land | `takeoff 8;triangle 25;land` | 0.13 / 0.84 m |
| fly a circle with radius 10 m at 12 meters then land | `takeoff 12;circle 10;land` | 0.22 / 0.85 m |
| fly a 30 by 10 rectangle at 15 m and land | `takeoff 15;rect 30 10;land` | 0.14 / 0.83 m |
| 10 metre yükseklikte 20 metre kare çiz sonra in | `takeoff 10;square 20;land` | 0.14 / 0.82 m |
| 15 metre yüksekliğe kalk, 30 metre ileri git ve sonra iniş yap | `takeoff 15;forward 30;land` | 0.09 / 0.82 m |
| kenarı 15 metre olan üçgen yap ardından yere in | `triangle 15;land` | 0.13 / 0.82 m |
| go to x 20 y -20 at 10 meters, hover for 3 seconds then land | `takeoff 10;goto 20 -20;hover 3;land` | 0.11 / 0.82 m |
| take off to 5 meters, fly a 10 meter square twice, then land | `takeoff 5;square 10 x2;land` | 0.21 / 0.84 m |

![Six SITL flights, top view: planned (dashed) and flown (solid)](docs/img/sitl_paths.png)

**Plan accuracy: tiny LM vs. hand-written regex rules** (exact = the whole plan is right).
The handwritten sets were written by us, with phrasings the training templates never produced, so they are the honest test.

| Test set | Commands | Tiny LM | Regex rules |
|---|---:|---:|---:|
| synthetic English (unseen seed) | 309 | **100 %** | 25 % |
| synthetic Turkish (unseen seed) | 191 | **100 %** | 4 % |
| handwritten, not in training | 39 | **97 %** | 41 % |
| handwritten outdoor (5 to 50 m, ArduPilot scale) | 29 | **100 %** | 34 % |
| handwritten safety (`in` / `inme`, refusals) | 44 | **98 %** | 9 % |
| sumo states (all 576) | 576 | **100 %** agreement with the rule teacher | |
| sumo coach sentences | 37 | 81 % | |

Speed: 33 ms median per drone command, 32 ms per sumo decision (Python/NumPy, laptop CPU).

**Sumo in real Webots:** 4 games in the official wrestling world (Webots R2023b, its own referee and example
opponent), one per coach style: **4 wins by knock-out**. The example opponent only waves and does not fight back,
so this shows the whole controller works in the real competition world (camera, fall detection, get-up, LM
decisions), not that it beats strong robots. Details: [`eval/sumo_webots_games.json`](eval/sumo_webots_games.json).

## 4. Safety and failure handling

| Situation | What happens | Checked in |
|---|---|---|
| `sonra in` / `then land` | plan ends with `land` | `tests/test_core.py::test_turkish_suffix_negation` |
| `sonra inme` / `but do not land` (one letter different!) | plan ends with `stay`, the drone keeps hovering | same test, SITL flight `eval/sitl/inme.csv` |
| Command the drone cannot or must not do (`fotoğraf çek`, `follow the red car`, `ankaraya uç`) | model answers `reject`, the drone does not take off | `test_model_on_safety_sentences` |
| Plan breaks a limit (`fly a 500 meter square`, `200 metre yüksekliğe kalk`) | refused by the validator; never "repaired" by the regex rules | `test_limits_are_refused` |
| Model writes text that is not a valid plan | regex rules are tried, then the safe default `hover 3;land` | `tinyllm/runtime.py` (`CommandParser.drone`) |
| Sumo model writes an unknown action | the rule teacher's action is used | `CommandParser.sumo` |
| Simulator not running / no position from the drone | stops before arming, nothing flies | `tests/test_flight_failures.py` |
| Arming refused | stops, no take-off | same file |
| Waypoint not reached, take-off refused, any error in the air | **failsafe landing** where the drone is, then a clear error | same file |
| Ctrl+C during the flight | failsafe landing | same file |
| Even the landing command fails (link lost) | error says so and tells you to take over in MAVProxy | same file |
| Sumo robot falls (the competition NAO has no inertial unit) | accelerometer detects it, LM answers `get_up` | real Webots games |

Limits: altitude 0.3 to 30 m; shapes, moves and go-to points up to 50 m (inside the 150 m SITL geofence);
hover up to 30 s; repeats 1 to 5.

## 5. Quick start (no simulator)

The trained weights are already in [`weights/`](weights/). Only NumPy is needed.

```bash
pip install numpy
python -m tinyllm.cli "fly a 20 m circle at 10 m then land"
python ardupilot/llm_flight.py --dry-run "10 metre yükseklikte 20 metre kare çiz sonra in"   # shows the kontrol.py calls
python -m tinyllm.cli --coach "dikkatli ol"
```

## 6. Fly the drone in the course simulator (ArduPilot SITL)

We use the course simulator package [`ardu-sim`](https://github.com/savastakan/ardu-sim) unchanged (Windows).

1. In the `ardu-sim` folder run `Kur.bat` once (installs Python, MAVProxy and ArduCopter SITL into that folder).
2. Download this repository (**Code → Download ZIP**) and unzip it, for example to your Desktop.
3. Start the simulator: `Simulasyonu Baslat.bat`. Wait about 30 seconds, until the vehicle has a GPS position.
4. Open `Betik Konsolu.bat` and type (once): `python -m pip install numpy matplotlib`
5. Fly a sentence (tip: type `python `, then drag `llm_flight.py` into the window):

   ```
   python C:\Users\YOU\Desktop\webots-tinyllm-robots\ardupilot\llm_flight.py "fly a 20 meter square at 10 meters then land"
   ```

   The script prints the tiny LM's plan and the `kontrol.py` calls, then flies them on `udpin:127.0.0.1:14560`.
   Watch it on the MAVProxy map, or in 3D with `FlightGear Goruntusu.bat`.
6. Plot planned vs flown path: `python ...\ardupilot\plot_flight.py flight_log.csv` → `flight_plot.png`.
7. Optional, the full test (10 sentences, about 15 minutes): `python ...\ardupilot\evaluate_sitl.py`.

Only one script can use port 14560 at a time, so close other scripts first.
On Linux or macOS, build ArduCopter SITL from <https://github.com/ArduPilot/ardupilot> and start it with the same
command line as `Simulasyonu Baslat.bat`
(`arducopter -w --model + --speedup 1 --defaults copter.parm -I0 --serial1 udpclient:127.0.0.1:14560`,
then `mavproxy.py --master tcp:127.0.0.1:5760 --out 127.0.0.1:14550`).

| File | What it does |
|---|---|
| `ardupilot/kontrol.py` | course starter code, unchanged (`set_mode`, `arm`, `takeoff`, `goto`, `land`) |
| `ardupilot/llm_flight.py` | sentence → tiny LM → plan → `kontrol.py` calls; logs the flown path to CSV |
| `ardupilot/evaluate_sitl.py` | flies `eval/sitl_commands.tsv` and scores every flight |
| `ardupilot/plot_flight.py` | planned vs flown path and path error |

An earlier version of the drone part for Webots (Mavic 2 Pro) is kept in [`webots/`](webots/).

## 7. Run the sumo robot (webots.cloud wrestling)

Every time a NAO motion ends, the robot describes its situation as text (opponent position and size in the
camera, fallen or not, near the ring edge, match time). The tiny LM picks one of 8 actions (`get_up`, `push`,
`advance`, `turn_left`, ...), and each action plays a NAO motion file. A coach sentence sets the style.
Details and our competition proposal are in [`sumo/README.md`](sumo/README.md) and the report.

To enter the competition, following the official steps of <https://github.com/cyberbotics/wrestling>:

1. On the wrestling repository click **Use this template** to create your own repository.
2. In **this** repository run `scripts/package_sumo.sh` (copies the tiny LM and weights into `sumo/participant/`).
3. Copy everything in `sumo/participant/` into `controllers/participant/` of your new repository.
4. Replace the template's `participant.json` with ours (`sumo/participant.json`) and set your name and country.
5. If numpy is missing, add the line in `sumo/Dockerfile.snippet` to `controllers/Dockerfile`.
6. Commit and push to `main`. GitHub Actions checks the entry and plays a game; results are in the Actions tab.

To play a game on your own computer (Webots R2023b, no window needed):
`scripts/run_sumo_match.sh <path-to-wrestling-repo> "be careful and do not fall"`.

## 8. Train and test it yourself

```bash
pip install -r requirements.txt
python -m pytest tests          # 81 tests: command language, safety, trained model, flight failures (about 3 s, NumPy only)
python -m tinyllm.train         # about 40 min on a 4-core CPU, writes weights/tinyllm.pt
python -m tinyllm.export        # NumPy + website weights
python -m tinyllm.evaluate      # accuracy vs regex rules, latency, size → eval/results.json
python scripts/make_figures.py  # report figures
python scripts/build_report.py  # report.md / .docx / .pdf (needs pandoc and LibreOffice)
```

To fine-tune the **original stories260K checkpoint** instead of training from scratch, download `stories260K.pt`
and `tok512.model` from <https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K>, then:

```bash
pip install sentencepiece
python -m tinyllm.train --init stories260K.pt --tokenizer tok512.model --out weights_sp
```

## 9. Project structure

```
tinyllm/
  model.py        Llama model in PyTorch (llama2.c parameter names)
  data.py         synthetic training data: drone (EN/TR), coach, sumo states + rule teacher
  tokenizer.py    character tokenizer
  train.py        training / fine-tuning
  export.py       weights for NumPy, int8 and the website
  runtime.py      NumPy inference + CommandParser (LM → validator → fallbacks)
  dsl.py          command language, safety limits, waypoints, regex baseline
  evaluate.py     accuracy, latency and size → eval/results.json
  cli.py          try a sentence from the command line
ardupilot/        drone in ArduCopter SITL with the course kontrol.py (main drone part)
sumo/             wrestling participant controller and competition files
webots/           earlier drone version for Webots (Mavic 2 Pro world, controller, plot)
weights/          trained model (PyTorch, NumPy, int8) and training log
eval/             handwritten test sets, results.json, SITL flight logs and sitl_results.json
tests/            unit tests and flight failure tests (pytest)
report/           report (Markdown source, PDF, DOCX) and figures
docs/             project website (GitHub Pages) and demo images
scripts/          figures, report build, sumo packaging, headless sumo game
```

## 10. Limitations and honest notes

- The SITL tests used ArduCopter 4.6.3 built on Linux; the course package uses the Windows build.
  The command line, parameters and starter code are the same.
- `kontrol.goto` stops 1 m before each point, so shapes smaller than about 3 m are rough.
- Training data comes from templates, so unusual phrasings can still fail. Mistakes left on the handwritten sets:
  "go up two meters then come back down two meters" gives `up 2;back 2` instead of `up 2;down 2`, and
  "deliver this package to my friend" is not refused. Coach sentences: 7 of 37 wrong (for example "kendini koru").
- Fixed in the second fine-tune: `10 metre yükseklikte 20 metre kare çiz` (height of 10 m or more, no ending) used to be
  refused, because the refusal data had "large number + yükseklik". Counter-examples fixed it (0 of 210 such sentences
  refused now) and the coach score went from 69 % to 81 %. The 10 SITL sentences give the same plans as before.
- The sumo policy was learned from a rule teacher, not from real games yet, and its vision is a simple colour-blob detector.
  It has only played the example opponent locally, not an official competition game.
- Next steps: more paraphrases (Tatoeba / OPUS-MT), voice commands with Moonshine Micro, and running the int8 model
  on a simulated microcontroller (Wokwi).

## 11. Türkçe özet

230 bin parametreli küçük bir dil modeli (stories260K ile aynı Llama yapısı), Türkçe veya İngilizce bir cümleyi
kısa bir robot planına çevirir: `10 metre yükseklikte 20 metre kare çiz sonra in` → `takeoff 10;square 20;land`.
Plan önce bir doğrulayıcıdan geçer, sonra dersin `kontrol.py` dosyasıyla ArduCopter SITL'de uçurulur.
SITL'de 10 uçuşun 10'u başarılı oldu (ortalama yol hatası 0,14 m). Uçuşta bir hata olursa drone olduğu yere iner. Model `in` ile `inme` farkını ayırt eder
(`inme` → drone havada kalır) ve yapılamayacak komutları (`fotoğraf çek`, `500 metre kare`) reddeder.
Aynı model, webots.cloud güreş (sumo) yarışmasında NAO robotunun bir sonraki hareketini de seçer;
gerçek Webots'ta örnek rakibe karşı 4 maçın 4'ünü kazandı.
Kurulum ve çalıştırma adımları yukarıdaki 5. ve 6. bölümlerdedir.

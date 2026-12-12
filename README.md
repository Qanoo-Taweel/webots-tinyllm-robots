# Tiny LM robot pilots

**Qunoo A K Taweel (23291712) · Zeynep Arican (24290319)**
Software engineering for AI

A **230K-parameter language model** (the same Llama shape as Karpathy's *stories260K*) turns a sentence
into robot commands, in English or Turkish:

| Robot | Sentence | Tiny LM output |
|---|---|---|
| Drone (ArduCopter SITL, course `kontrol.py`) | `fly a 20 meter square at 10 meters then land` | `takeoff 10;square 20;land` |
| Drone | `10 metre yükseklikte 20 metre kare çiz sonra in` | `takeoff 10;square 20;land` |
| Sumo coach (NAO wrestling, Webots) | `attack hard and push him out` | `aggressive` |
| Sumo state | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |

The model only **plans**. Normal control code does the moving: for the drone that is the course starter code
`kontrol.py` (`set_mode`, `arm`, `takeoff`, `goto`, `land`) and the ArduPilot autopilot; for the NAO it is motion files.
A validator checks every plan; if it is wrong we fall back to regex rules, then to "hover and land".

- Website with a live in-browser demo: <https://qanoo-taweel.github.io/webots-tinyllm-robots/> (or open [`docs/index.html`](docs/index.html) in a browser)
- Report: [`report/report.pdf`](report/report.pdf)
- Flights in ArduCopter SITL: [`eval/sitl_results.json`](eval/sitl_results.json), paths in [`eval/sitl/`](eval/sitl/)

## Quick start (no simulator, no training)

The trained weights are already in `weights/`.

```bash
pip install numpy
python -m tinyllm.cli "fly a 20 m circle at 10 m then land"
python ardupilot/llm_flight.py --dry-run "10 metre yükseklikte 20 metre kare çiz"   # shows the kontrol.py calls
python -m tinyllm.cli --coach "dikkatli ol"
```

**Safe ranges.** Altitude 0.3 to 30 m; shapes, moves and go-to points up to 50 m; hover up to 30 s; repeats 1 to 5.
`sonra in` / `then land` ends with a landing, `sonra inme` / `but do not land` keeps the drone hovering (`stay`),
and anything the drone cannot or must not do (`fotoğraf çek`, `fly a 500 meter square`) is refused (`reject`): it does not take off.

## Fly the drone in the course simulator (ArduCopter SITL, Windows)

We use the course simulator package [`ardu-sim`](https://github.com/savastakan/ardu-sim) unchanged.

1. In the `ardu-sim` folder run `Kur.bat` once (installs Python, MAVProxy and ArduCopter SITL into that folder).
2. Download this repository (**Code → Download ZIP**) and unzip it, for example to your Desktop.
3. Start the simulator: `Simulasyonu Baslat.bat` (or the "SITL + MAVProxy Başlat" shortcut). Wait about 30 seconds,
   until the vehicle has a GPS position.
4. Open `Betik Konsolu.bat` and type (once): `python -m pip install numpy matplotlib`
5. Fly a sentence (tip: type `python `, then drag `llm_flight.py` into the window):

   ```
   python C:\Users\YOU\Desktop\webots-tinyllm-robots\ardupilot\llm_flight.py "fly a 20 meter square at 10 meters then land"
   ```

   The script prints the tiny LM's plan and the `kontrol.py` calls, then flies them on `udpin:127.0.0.1:14560`.
   Watch it on the MAVProxy map, or in 3D with `FlightGear Goruntusu.bat` (FlightGear installed separately).
6. Plot planned vs flown path: `python C:\...\ardupilot\plot_flight.py flight_log.csv` → `flight_plot.png`.
7. Optional, the full test (10 sentences, about 15 minutes): `python C:\...\ardupilot\evaluate_sitl.py`.

Only one script can use port 14560 at a time, so close `kontrol.py` or other scripts first.
On Linux or macOS, build ArduCopter SITL from <https://github.com/ArduPilot/ardupilot> and start it with the same
command line as `Simulasyonu Baslat.bat` (`arducopter -w --model + --speedup 1 --defaults copter.parm -I0 --serial1 udpclient:127.0.0.1:14560`,
then `mavproxy.py --master tcp:127.0.0.1:5760 --out 127.0.0.1:14550`).

| File | What it does |
|---|---|
| `ardupilot/kontrol.py` | course starter code, unchanged (connects on import; `set_mode`, `arm`, `takeoff`, `goto`, `land`) |
| `ardupilot/llm_flight.py` | sentence → tiny LM → plan → `kontrol.py` calls; logs the flown path to CSV |
| `ardupilot/evaluate_sitl.py` | flies `eval/sitl_commands.tsv` and scores every flight |
| `ardupilot/plot_flight.py` | planned vs flown path and path error |

## Run the sumo robot

See [`sumo/README.md`](sumo/README.md). In short: fork <https://github.com/cyberbotics/wrestling>,
run `scripts/package_sumo.sh`, copy `sumo/participant/*` into `controllers/participant/` of the fork, push.

## How to submit to the webots.cloud competition

We follow the official steps of the Humanoid Robot Wrestling competition (<https://github.com/cyberbotics/wrestling>):

1. On <https://github.com/cyberbotics/wrestling> click **Use this template** → create your own repo.
   If the repo is private, add the organizer account named in the template README as a collaborator.
2. In **this** repo run `scripts/package_sumo.sh` (copies the tiny LM and weights into `sumo/participant/`).
3. Copy everything in `sumo/participant/` into `controllers/participant/` of your new repo
   (only that folder is evaluated).
4. Replace the template's `participant.json` with ours (`sumo/participant.json`) and set your name and country.
5. If numpy is missing, add the line in `sumo/Dockerfile.snippet` to `controllers/Dockerfile`.
6. Commit and push to `main`. GitHub Actions checks the entry and plays a game. Results and logs are in the Actions tab,
   and the organizer opens an issue if something fails. You can also run the "Trigger Test Game" workflow.

## Train and test it yourself

```bash
pip install -r requirements.txt
python -m tinyllm.train        # ~40 min on a 4-core CPU, writes weights/tinyllm.pt
python -m tinyllm.export       # NumPy + website weights
python -m tinyllm.evaluate     # accuracy vs regex rules, latency, size
python scripts/make_figures.py # report figures
python scripts/build_report.py # report.md / .docx / .pdf (needs pandoc and LibreOffice)
```

Fine-tune the **original stories260K checkpoint** instead of training from scratch
(download `stories260K.pt` and `tok512.model` from <https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K>):

```bash
pip install sentencepiece
python -m tinyllm.train --init stories260K.pt --tokenizer tok512.model --out weights_sp
```

## Folder map

```
tinyllm/      the model: data generator, training, NumPy runtime, command language, evaluation
weights/      trained weights (PyTorch, NumPy, int8)
ardupilot/    drone in ArduCopter SITL with the course kontrol.py (main drone part)
webots/       earlier drone version for Webots (Mavic 2 Pro world + controller)
sumo/         wrestling participant controller
docs/         project website (GitHub Pages ready)
eval/         handwritten test sets, results.json, SITL flight logs and sitl_results.json
report/       report (md, pdf) and figures
scripts/      plots and packaging
```

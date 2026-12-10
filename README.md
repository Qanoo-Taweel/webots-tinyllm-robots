# Tiny LM robot pilots

**Qunoo A K Taweel (23291712) · Zeynep Arican (24290319)**
Software for AI, second assignment

A **230K-parameter language model** (the same Llama shape as Karpathy's *stories260K*) turns a sentence
into robot commands, in English or Turkish:

| Robot | Sentence | Tiny LM output |
|---|---|---|
| Drone (Webots, DJI Mavic 2 Pro) | `fly a 2 meter square at 1.5 meters then land` | `takeoff 1.5;square 2;land` |
| Drone | `1,5 metre yükseklikte 2 metre kare çiz` | `takeoff 1.5;square 2` |
| Sumo coach (NAO wrestling) | `attack hard and push him out` | `aggressive` |
| Sumo state | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |

The model only **plans**. Normal control code (PID for the drone, motion files for the NAO) does the moving.
A validator checks every plan; if it is wrong we fall back to regex rules, then to "hover and land".

- Website with a live in-browser demo: <https://qanoo-taweel.github.io/webots-tinyllm-robots/> (or open [`docs/index.html`](docs/index.html) in a browser)
- Report: [`report/report.pdf`](report/report.pdf)

## Quick start (5 minutes, no training needed)

The trained weights are already in `weights/`.

```bash
pip install numpy
python -m tinyllm.cli "fly a 2 m circle then land"
python -m tinyllm.cli --coach "dikkatli ol"
```

## Run the drone in Webots

1. Install **Webots R2025a** (free): <https://cyberbotics.com>
2. `pip install numpy` for the Python that Webots uses.
3. Open `webots/worlds/drone_path.wbt`. The drone flies the command in its `customData` field.
4. To change the command: click the Mavic in the scene tree → `customData` → type a new sentence → reset (⟲).
5. After the flight: `pip install matplotlib && python scripts/plot_flight.py` → `flight_plot.png` (planned vs flown path).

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
webots/       drone world + controller
sumo/         wrestling participant controller
docs/         project website (GitHub Pages ready)
eval/         handwritten test sets + results.json
report/       report (md, pdf) and figures
scripts/      plots and packaging
```

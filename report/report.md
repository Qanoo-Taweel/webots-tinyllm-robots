---
title: "Tiny LM robot pilots: a 230K-parameter language model that plans drone paths and sumo moves"
author:
  - Qunoo A K Taweel (23291712)
  - Zeynep Arican (24290319)
date: "Software for AI, second assignment, December 2026"
---

# 1. Task

The assignment points to the Webots robot simulator and its competition site, webots.cloud. It has two parts:

1. **Drone:** make a drone follow a path, using a language model.
2. **Sumo:** propose an idea for the humanoid **sumo-style wrestling** competition (two NAO robots in a ring; a robot loses if it stays down for 10 s, otherwise the robot that covered more of the ring wins after 3 minutes).

We had to use one of the small models from the course list (stories260K, BabyLM, OPUS-MT, Moonshine Micro, and others). All of them are built for very small hardware, so our goal was a **language model small enough for a microcontroller that is still useful in the robot loop**.

*Assumption:* we found no official drone competition on webots.cloud, so we used the Webots DJI Mavic 2 Pro model. The same planner could drive a Gazebo drone, because only the low-level controller is simulator-specific.

# 2. Idea

One tiny model, three jobs. The model only *plans*. Normal control code does the moving.

![Pipeline: sentence to tiny LM to command text to validator to robot](pipeline.png){width=100%}

| Job | Input | Output |
|---|---|---|
| D: drone command | `fly a 2 meter square at 1.5 meters then land` | `takeoff 1.5;square 2;land` |
| C: sumo coach | `attack hard and push him out` | `aggressive` |
| S: sumo state | `sty=agg opp=center dist=near me=up edge=safe t=mid` | `push` |

**Why a small command language and not JSON?** The model writes `square 2`, not `{"type":"shape","name":"square","size":2}`. Short outputs are much easier for a tiny model to learn. Python then turns the text into JSON and checks it.

**Safety.** Every plan goes through a validator (grammar plus limits: altitude 0.3 to 5 m, sizes 0.2 to 10 m). If the model's answer is invalid, we use a regex parser, and if that fails too, the drone hovers and lands.

# 3. Model and data

- **Model:** Llama architecture with exactly the stories260K shape: 5 layers, dimension 64, 8 attention heads, 4 key/value heads, RoPE, SwiGLU, tied embeddings. With our 55-symbol character vocabulary it has **230,784 parameters** (stories260K has 260K because its vocabulary is 512 tokens). The code uses llama2.c parameter names, so `train.py --init stories260K.pt` fine-tunes the original checkpoint.
- **Data:** 80,000 synthetic examples from templates: 75% drone commands (35% of them in Turkish), 10% coach sentences, 15% sumo states. Numbers appear as digits, decimals with a comma, and words ("two and a half", "bir buçuk").
- **Training:** 5,000 steps, batch 96, AdamW, cosine learning rate, loss only on the answer part. About 39 minutes on a 4-core laptop CPU.
- **Running it:** we wrote the model again in pure NumPy for the Webots controllers and in JavaScript for the website, so no PyTorch is needed at run time. Outputs match PyTorch to within 1e-6.
- **Size:** 915 KB as float32, **225 KB as int8**. That fits easily in the 2 MB flash of the STM32 used in the TinyStories-260K-on-Cortex-M7 article.

# 4. Drone controller (Webots)

The Mavic 2 Pro controller reads the sentence from the robot's `customData`, calls the tiny LM once, and turns the plan into waypoints every 0.5 m (square, rectangle, triangle, circle, relative moves, go-to, hover, land, repeats). A stabiliser in the style of the official Webots Mavic sample keeps roll, pitch and altitude steady. An outer loop turns the drone towards the next waypoint and pitches forward, slowing down near it. The flight is logged to CSV, and `plot_flight.py` draws the planned and flown paths and the tracking error.

![Paths planned from real model outputs (top view, metres; the blue dot is the start)](plans.png){width=100%}

# 5. Sumo controller (wrestling competition)

Every time a NAO motion ends, the robot describes its situation: where the opponent is in the camera (left, centre, right, none) and how big it looks (near, mid, far), whether it has fallen (inertial unit), whether it is near the ring edge (GPS, if available), and the match time. The tiny LM picks one of 8 actions: `get_up`, `back_to_center`, `push`, `advance`, `turn_left`, `turn_right`, `search`, `explore`. Each action plays a NAO motion file.

The policy was learned from a rule "teacher" (knowledge distillation). The teacher encodes the competition rules: get up first (to avoid the 10-second knock-out), never fight at the edge unless we are pushing, and explore late in the match because coverage decides a time-out. The coach sentence changes the style. **Our proposal for the competition** is to keep this structure and replace the teacher with real game results: record many games against the example robots, label the actions that led to a win, and retrain the same tiny model. It is fast enough (49.3 ms per decision) for the competition's 3-CPU limit and uses no GPU.

# 6. Results

| Test set | Commands | Tiny LM exact | Regex rules exact | Tiny LM valid |
|---|---:|---:|---:|---:|
| synthetic EN | 307 | **100%** | 33% | 100% |
| synthetic TR | 193 | **100%** | 5% | 100% |
| handwritten EN | 24 | **92%** | 67% | 100% |
| handwritten TR | 16 | **100%** | 0% | 100% |
| handwritten, unseen only | 36 | **94%** | 39% | 100% |

- Coach sentences we wrote ourselves: **85%** correct (13 sentences).
- Sumo: the tiny LM agrees with the teacher on **100.0%** of all 576 possible states.
- Speed: **63.9 ms** median per drone command in Python/NumPy on a laptop CPU.

*Exact* means the whole plan is correct. The synthetic test commands come from a different random seed, and any command that also appears in the training data was removed. The **handwritten** sets were written by us and include phrasings the templates never produced, so they are the honest test. 4 of the 40 handwritten commands happen to be identical to a training sentence, so the last row shows the other 36 only. The regex rules work for plain English with digits but miss number words and Turkish, while the tiny LM handles both. The tiny LM's mistakes on the handwritten set: "go up two meters then come back down two meters" gave `up 2;back 2` instead of `up 2;down 2`; "draw a big circle of radius 3 meters" gave `right 3` instead of `circle 3`. Both use words the training templates never contained ("come back down", "big").

# 7. Limits and next steps

- The figures in this report show the *planned* paths. The flown path and tracking error come from running the Webots world and `scripts/plot_flight.py`, and the PID gains may need tuning for very small shapes.
- The sumo vision is a simple colour-blob heuristic, and edge detection needs a GPS.
- Training data is template-based, so unusual phrasings can fail. More paraphrases (for example from Tatoeba sentence pairs) and the OPUS-MT translation step (`tinyllm/translate.py`) would help.
- Next: Moonshine Micro for voice commands, BabyLM as a larger comparison model, and running the int8 model on a simulated ESP32 or STM32 in Wokwi or Mokxi.

**Code, weights and website:** github.com/Qanoo-Taweel/webots-tinyllm-robots

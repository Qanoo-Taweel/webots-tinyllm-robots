#!/usr/bin/env bash
# Copy the tiny LM and its weights into sumo/participant so the folder is self-contained.
# Then copy sumo/participant/* into controllers/participant/ of your wrestling fork.
set -e
cd "$(dirname "$0")/.."
rm -rf sumo/participant/tinyllm sumo/participant/weights
mkdir -p sumo/participant/tinyllm sumo/participant/weights
cp tinyllm/__init__.py tinyllm/dsl.py tinyllm/data.py tinyllm/maze.py tinyllm/tokenizer.py tinyllm/runtime.py sumo/participant/tinyllm/
cp weights/tinyllm.npz weights/config.json sumo/participant/weights/
echo "Packaged. Now copy sumo/participant/* into <your-wrestling-fork>/controllers/participant/"

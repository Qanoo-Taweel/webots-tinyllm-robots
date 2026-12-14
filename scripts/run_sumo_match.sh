#!/usr/bin/env bash
# Play one wrestling game in real Webots (no window) with our tiny LM participant.
#
#   scripts/run_sumo_match.sh <path-to-wrestling-repo> [coach sentence]
#
# Needs Webots R2023b (WEBOTS_HOME) and, on a server without a screen, xvfb-run.
# The wrestling repo is https://github.com/cyberbotics/wrestling (its own opponent and referee are used).
set -e
WRESTLING="$1"; COACH="${2:-attack hard and push him out}"
[ -d "$WRESTLING/worlds" ] || { echo "usage: $0 <wrestling-repo> [coach sentence]"; exit 1; }
cd "$(dirname "$0")/.."
bash scripts/package_sumo.sh > /dev/null
cp -r sumo/participant/* "$WRESTLING/controllers/participant/"
echo "$COACH" > "$WRESTLING/controllers/participant/coach.txt"
RUN="${WEBOTS_HOME:-/usr/local/webots}/webots --batch --mode=fast --no-rendering --minimize --stdout --stderr"
command -v xvfb-run > /dev/null && RUN="xvfb-run -a $RUN"
cd "$WRESTLING"
timeout 1800 $RUN worlds/wrestling.wbt 2>&1 | grep --line-buffered -E "tiny LM|wins|KO|coverage|performance" &
PID=$!
# the referee prints the result and exits; Webots itself keeps running, so stop it then
STARTED=0
while kill -0 $PID 2> /dev/null; do
  sleep 5
  if pgrep -f "referee.py" > /dev/null; then STARTED=1
  elif [ $STARTED = 1 ]; then sleep 2; pkill -f webots-bin || true; break; fi
done
wait $PID 2> /dev/null || true

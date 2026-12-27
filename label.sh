#!/bin/bash
cd "$(dirname "$0")"
PY=.venv-linux/bin/python
MAX_WAITING=20

# Requests a previous run already sent are left to finish (their labels are saved); only old loops stop.
pkill -f "[r]un_dataset.sh loop"
# only the main loop of an old run: its parent is not itself a label.sh (SIGKILL skips its trap)
for pid in $(pgrep -f "^/bin/bash \./label\.sh$"); do
    parent=$(ps -o ppid= -p "$pid" | tr -d ' ')
    [ "$pid" != $$ ] && [ -n "$parent" ] && ! ps -o args= -p "$parent" | grep -q "^/bin/bash \./label\.sh$" \
        && kill -KILL "$pid" 2>/dev/null
done
trap 'pkill -f "[m]edquill.dataset.youtube label"; echo; echo "stopped"; exit' INT TERM
echo "Labelling with Gemini (all GEMINI_API_KEY_<n> in .env, in turn): 1 request every 65 s (next key each time), answers shown as they arrive. Ctrl+C stops it;"
echo "A key Gemini says is at its daily limit is skipped until its reset; when every key is, sending pauses and restarts by itself."
echo "./progress.sh starts the background labelling again."
echo

n=0
while true; do
    wait_s=$($PY -m medquill.dataset.youtube keywait 2>/dev/null)
    if [ "${wait_s:-0}" -gt 0 ] 2>/dev/null; then
        echo "=== $(date '+%H:%M') every key is at Gemini's daily limit: paused, sending again at $(date -d "+$wait_s sec" '+%a %H:%M') ==="
        sleep "$wait_s"
        continue
    fi
    waiting=$(pgrep -fc "[m]edquill.dataset.youtube label")
    if [ "$waiting" -ge $MAX_WAITING ]; then
        sleep 5  # 20 already waiting for answers: send the next one as soon as one finishes
        continue
    else
        n=$((n + 1))
        echo "=== $(date '+%H:%M') request #$n sent ($((waiting + 1)) waiting) ==="
        ( $PY -u -m medquill.dataset.youtube label --one 2>&1 | grep --line-buffered -v -e WARNING -e "clips to label" \
            | sed -u "s/^/[#$n, sent $(date '+%H:%M')] /" | tee -a data_yt/label.log ) &
    fi
    sleep 65  # 65 s between requests (user 2026-11-06)
done

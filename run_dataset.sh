#!/bin/bash
# Continue the YouTube dataset after a restart: download + Gemini labelling, in the background.
# Both continue where they stopped. Logs: data_yt/download.log, data_yt/label.log.
#   ./run_dataset.sh          start
#   ./run_dataset.sh stop     stop both
cd "$(dirname "$0")"
PY=.venv-linux/bin/python

if [ "$1" = "stop" ]; then
    pkill -f "medquill.dataset.youtube (download|label)"; pkill -f "run_dataset.sh loop"; pkill -f "[l]abel.sh"; pkill -x yt-dlp
    echo "stopped"; exit
fi
if [ "$1" = "loop" ]; then  # labelling in the background, the same as ./label.sh (2 parallel requests a minute)
    exec ./label.sh > /dev/null 2>&1   # label.sh writes every answer to data_yt/label.log
fi
if [ ! -d data_yt/dataset ]; then
    echo "data_yt is not reachable: is the Storage drive mounted? (open it once in the file manager)"; exit 1
fi
if pgrep -f "medquill.dataset.youtube download" > /dev/null; then echo "already running"; exit; fi
rm -rf data_yt/dataset/tmp
setsid nohup $PY -u -m medquill.dataset.youtube download 1000 >> data_yt/download.log 2>&1 < /dev/null &
setsid nohup "$0" loop > /dev/null 2>&1 < /dev/null &
echo "download and labelling started in the background (safe to close this terminal)"
echo "progress:  $PY -m medquill.dataset.youtube stats"

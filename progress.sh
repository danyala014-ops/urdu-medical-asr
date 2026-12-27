#!/bin/bash
# ONE COMMAND for the dataset:  ./progress.sh
# Starts downloading + labelling if they are not running yet, then shows the progress in the browser.
cd "$(dirname "$0")"
./run_dataset.sh > /dev/null
echo "Building the progress page (takes a few seconds)..."
.venv-linux/bin/python -m medquill.dataset.youtube view > /dev/null 2>&1
firefox data_yt/dataset/index.html > /dev/null 2>&1 &
echo "Opened in Firefox. Run ./progress.sh again any time to see the latest numbers."

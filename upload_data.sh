#!/bin/bash
# ONE COMMAND: send only the new labelled YouTube clips (+ the latest labels) to Kaggle.  ./upload_data.sh
# (./upload_data.sh --dry-run = only show what would be sent). Log: data_yt/upload_data.log
cd "$(dirname "$0")"
.venv-linux/bin/python -m medquill.training.kaggle_data "$@" 2>&1 | tee -a data_yt/upload_data.log

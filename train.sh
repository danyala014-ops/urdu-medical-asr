#!/bin/bash
# ONE COMMAND: start the next Kaggle training run on the account with the most GPU time left.
#   ./train.sh --check   only shows both accounts' GPU time and whether everything is shared (sends nothing)
#   ./train.sh           checks, then starts the run (only when the user said "start it")
cd "$(dirname "$0")"
.venv-linux/bin/python kaggle_train.py "$@" 2>&1 | tee -a data_yt/train_sh.log

#!/bin/bash
# ONE COMMAND to hand-correct the YouTube test clips: ./correct.sh   (Ctrl+C to stop; saves are kept at once)
cd "$(dirname "$0")"
PY=.venv-linux/bin/python
$PY correct_test_set.py prepare   # adds newly labelled held-out clips, up to 300 + 150
(sleep 2; xdg-open http://localhost:8771 >/dev/null 2>&1) &
$PY correct_test_set.py serve

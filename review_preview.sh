#!/bin/bash
# ONE COMMAND to recheck the gemini-3-flash-preview labels: ./review_preview.sh   (Ctrl+C to stop; clicks are saved at once)
cd "$(dirname "$0")"
(sleep 2; xdg-open http://localhost:8772 >/dev/null 2>&1) &
.venv-linux/bin/python -m medquill.dataset.review_preview

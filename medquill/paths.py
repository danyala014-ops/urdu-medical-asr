"""Project folders, in one place. Every module builds its paths from these.

The code lives in medquill/; the data folders stay at the project root (most are git-ignored).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = ROOT / "models"          # fine-tuned speech models, speaker model, local LLMs
VOCAB = ROOT / "vocab"            # editable term lists
VOICES = ROOT / "voices"          # doctor voiceprint (private)
TRANSCRIPTS = ROOT / "transcripts"  # live_transcribe recordings (private)
EVAL_SETS = ROOT / "eval_sets"    # audio test sets + prescription test cases
RESULTS = ROOT / "results"        # benchmark outputs and API caches
DATA_YT = ROOT / "data_yt"        # YouTube dataset (link to the Storage drive)
VENV_BIN = ROOT / ".venv-linux" / "bin"
ENV_FILE = ROOT / ".env"

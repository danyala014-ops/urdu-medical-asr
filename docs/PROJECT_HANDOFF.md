# Project handoff: Urdu Medical ASR (FYP)

> **For the next Claude session.** Read this whole file before doing anything. It describes what was
> built, what was measured, where everything is, how the user likes to work, and what is pending.
> State as of **2026-11-21 (14:45 PKT)**. Verify anything time-sensitive (running jobs, Kaggle, git) first.
> **Start here: §13.0000000 (CURRENT STATE 2026-11-30: V15 installed; labelling switched to gemini-3-flash-preview -> labels_preview.jsonl, 45 h done, 38 h left, user rechecking before training; nothing running; next steps).**
> Rules that matter most: ZERO budget (§2), user is not a developer (give one simple command, e.g. `./progress.sh`,
> `./app.sh`, `./label.sh`, `./train.sh`, `./upload_data.sh`). Only push a Kaggle run when the user says "start it".
> §13 = YouTube real-speech dataset + Round 5–8 training. §12 = web app + prescription draft. §1–§9 = early speech-model work.
> Two people use the chat: **Danyal** (FYP author) and **Fawad** (teammate, technical).

---

## 1. The project in one paragraph

Final Year Project of **Danyal Ahmad** (Pakistan). Goal: an **offline speech-to-text model for
doctor–patient conversations in Urdu mixed with English**, small enough to run on an ordinary laptop
**CPU** (no GPU). The output must be **Urdu in Urdu script and English words (medical terms) in English
letters**, e.g. `ڈاکٹر صاحب، مجھے chest pain ہو رہا ہے`. The model is **Meta Omnilingual ASR CTC 300M**,
fine-tuned on a free **Kaggle T4 GPU** and exported to **int8 ONNX (365 MB)**. The stock model writes
Urdu mostly in **Hindi (Devanagari)** script; fine-tuning fixed that.

## 2. How the user wants to work (important)

- **ZERO BUDGET (teacher's rule, 2026-10-27): not a single dollar.** Only free tools/APIs/GPUs. Gemini billing plan
  cancelled (labelling stays free tier); ElevenLabs rejected. edge-tts free Pakistani voices work (ur-PK-AsadNeural,
  ur-PK-UzmaNeural; needs Bash without sandbox: websocket).

- **Not an ML/Kaggle expert.** Explain simply, step by step, with exact clicks. Avoid jargon.
- **No command-line arguments for Kaggle.** The training script is pasted into one Kaggle cell (or
  pushed by Claude with the Kaggle CLI). All options live in a SETTINGS block at the top.
- **Improve the model by training only.** The user explicitly does **not** want medical terms or
  spelling fixed outside the model (no word lists, no fuzzy term correction, no external language
  model). `medquill/asr/english_terms.py`/`vocab/` exist from earlier work but must **not** be applied to `omni-ft`.
- **No hospital/patient audio exists.** Data = public datasets + synthetic TTS speech + own recordings.
- **Always start Kaggle runs as a saved version** (Save Version → Save & Run All, or push with the CLI).
  Plain "Run All" in the draft session is lost when the session ends and cannot be fetched by API.
- **Kaggle GPU quota is only 6 hours/week** (not 30). Check before starting a run (see §8).
- Keep downloads small; the user worried about downloading the whole 100 GB dataset (we never do).
- Ask before deleting things or pushing to GitHub; the user has approved pushes of training code before.
- Write `models/`, voice recordings and secrets **never** to GitHub.
- **Keep the two project files up to date.** After every milestone (training round, new results,
  renamed files, decisions), update this file (`docs/PROJECT_HANDOFF.md`, for Claude) **and**
  `docs/PROJECT_DOCUMENTATION.md` (for the user's FYP documentation/thesis) in the same turn.

## 3. Environment

| Item | Value |
|---|---|
| Laptop | Linux Mint 22.3, Intel i5-10310U (8 threads), 16 GB RAM, no GPU |
| Project folder | `/home/danyal/Desktop/transcription` (git repo, branch `main`) |
| Python | `.venv-linux/` (Python 3.12, torch 2.14 CPU, transformers 5.17, onnxruntime 1.30, jiwer, librosa, weasyprint) |
| Run Python | `.venv-linux/bin/python ...` or `source .venv-linux/bin/activate` |
| GitHub | public repo **https://github.com/danyala014-ops/urdu-medical-asr** (MIT licence). `gh` CLI logged in as `danyala014-ops`; git user "Danyal Ahmad" with GitHub noreply email |
| Kaggle | CLI configured (`.venv-linux/bin/kaggle`), user **danyalahmad69**, training notebook **`danyalahmad69/notebooka64f9ecece`** (private, GPU T4, internet on) |
| Hugging Face | anonymous (no token on laptop). Use a temporary `HF_HOME` in a scratch folder for one-off downloads |

## 4. Repository layout

**Restructured 2026-12-27 (user: "structure the codebase ... production, easy to understand").** All Python
code is now the package `medquill/` (asr, app, prescription, dataset, training, evaluation, tools); run modules
with `.venv-linux/bin/python -m medquill.<folder>.<module>` from the project folder. Every path comes from
`medquill/paths.py` (ROOT, MODELS, VOCAB, VOICES, TRANSCRIPTS, EVAL_SETS, RESULTS, DATA_YT, VENV_BIN, ENV_FILE).
`tests/` → `eval_sets/`; handoff, documentation, COMMANDS.txt and report/ → `docs/`. The one-command `.sh`
scripts stay in the project folder with the same names, and `pgrep`/`pkill` patterns now match
`medquill.dataset.youtube` / `medquill.app.server`. Deleted the same day (user-approved): unused
`clinical_extraction.py`, 7 stray files named after pasted output (`HYP: …`, `REF: …`, `--…`), `edge_tts_sample.mp3`.
Old model copies (rounds 2-5, `data_yt/kaggle_v*out`, the 4B LLM) were NOT deleted: the user did not choose to.
Kaggle: `train_omni_kaggle.py` fetches `medical_sentences.py` from GitHub at `medquill/dataset/` first and falls
back to the old root path, so training works before and after the restructure is pushed. Checked after the
move: fleurs_urdu omni-ft transcripts byte-identical to `results/fleurs_urdu__omni-ft-v15.txt`, `benchmark_rx rules`
identical, speech server /health in both modes, `upload_data.sh --dry-run`, `train.sh --check`, web typecheck.
Work is on branch `restructure` (baseline commit before it).

| File | Purpose |
|---|---|
| `medquill/asr/engine.py` | Loads any model by name (`load_asr("omni-ft")`) and transcribes. `OmnilingualASR` runs the int8 ONNX with onnxruntime (input `x` = normalised 16 kHz audio, output logits over 9,812 chars, greedy CTC, blank id 0). For `omni-ft*`: one-script-per-word fix + filler removal (`uh`, `um`, …) |
| `medquill/app/live_transcribe.py` | Live microphone transcription with VAD; saves each session to `transcripts/live_<date>/` (wav + txt) |
| `medquill/evaluation/benchmark.py` | `python -m medquill.evaluation.benchmark eval_sets/<set> --models a,b` (also `gemini-3.8-flash`, cloud, public audio only) → WER, CER, Urdu CER, English-words-kept, RTF; transcripts to `results/<set>__<model>.txt` |
| `medquill/training/train_omni_kaggle.py` | The Kaggle training script (round 4 version, not yet run). Self-contained; fetches `medquill/dataset/medical_sentences.py` from GitHub raw |
| `medquill/dataset/medical_sentences.py` | Synthetic doctor–patient sentence generator: 264 English medical terms with Urdu-script pronunciations, Urdu + English templates, 28 HELD_OUT terms for an unseen-word test |
| `medquill/asr/devanagari_to_urdu.py` | Rule-based Hindi→Urdu re-spelling (used only by the old `omni-urdu` model option) |
| `medquill/asr/english_terms.py`, `vocab/english_terms.txt` | Old term-correction for `omni-urdu`; do not use for the fine-tune |
| `medquill/asr/speakers.py` | Doctor/Patient labels (added 2026-10-19). Doctor registers once (`python -m medquill.asr.speakers`, ~30 s speech, or `--file`) → `voices/doctor.npy` (git-ignored). `SpeakerLabeler.label(audio)` → Doctor if cosine sim ≥ 0.40 to the doctor voiceprint, else Patient; `?` if < 1 s. Model: NeMo TitaNet-Small ONNX (39 MB, sherpa-onnx `SpeakerEmbeddingExtractor`), auto-downloaded to `models/speaker/`. `medquill/app/live_transcribe.py` uses it automatically when registered (`--no-speakers` to disable) and writes `Doctor: …`/`Patient: …` lines to transcript.txt (per-utterance txt files stay unlabelled). `voices/doctor.npy` currently = the user's own voice (registered from eval_sets/own_voice_medical for testing) |
| `medquill/app/server.py` | Local HTTP speech server for the web app (stdlib, `127.0.0.1:8765`). Loads `omni-ft` + speaker labeler (+ optional LLM). Streams: `/stream/start`, `/stream/<id>/audio|flush|end` (raw float32 16 kHz chunks, `medquill/app/live_transcribe.py` VAD logic). `/register` (doctor voiceprint), `/extract` (`mode` fast = rules, full = rules + LLM), `/health`. Options: `--port`, `--model`, `--llm [file.gguf]`, `--llm-write`. Details §12 |
| `medquill/prescription/rules.py` | Keyword-rule prescription draft (the default). Sentence splitting at Urdu sentence-ending verbs, `find_terms` (English / Urdu-script / fuzzy medicine & test names from `medquill/dataset/medical_sentences.py` lists), Urdu-number doses + corrections, complaints, findings, vitals, diet/lifestyle/follow-up, patient requests, negation ("مت لیں"). `doctor_sentences()` for the LLM labeller. Details §12 |
| `medquill/prescription/llm.py` | Local LLM via llama.cpp (`LocalLLM` starts `llama-server`). Two modes: `label_sentences` + `add_labelled` (default: labels the doctor's own sentences) and `extract` + `combine` (old: model writes a draft). Details §12 |
| `medquill/evaluation/benchmark_rx.py` | Prescription-extraction benchmark: `python -m medquill.evaluation.benchmark_rx [--cases file] rules | <model.gguf> | hybrid:<gguf> | labels:<gguf> | labels-veto:<gguf>` → F1/P/R per section, key details, forbidden items, s/consult, RAM → `results/rx*__<method>.json` |
| `web/` | **Next.js 16 app** (the product). See §12 and `web/README.md` |
| `medquill/dataset/youtube.py` | **YouTube real-speech dataset**: search/sample/collect/consult/terms → download → label (`--blocked`) → normalize/review/agree/topics/voices/speakers → stats/view. See §13 |
| `run_dataset.sh` | Start (detached) / `stop` the dataset download + Gemini labelling loop (every 2 min) |
| `progress.sh`, `app.sh`, `label.sh` | The user's one-command scripts (progress page / web app / foreground labelling) |
| `docs/COMMANDS.txt` | All commands explained for the user (top: the three simple ones) |
| `data_yt` | Symlink to `/mnt/b98a…/urdu_asr_data/youtube` on the "Storage" partition (git-ignored): `dataset/` (clips, clips.jsonl, labels.jsonl, videos.jsonl, consult_checked.jsonl, index.html), `samples/`, `search.tsv`, logs |
| `.env` | API keys (git-ignored): `GEMINI_API_KEY`, `GEMINI_API_KEY_2` (= labelling key), `DEEPGRAM_API_KEY` |
| `medquill/tools/show_urdu.py` | Shows mixed Urdu/English text right-to-left in Firefox/VS Code (`urdu_view.html`); use it instead of pasting Urdu in chat |
| `medquill/asr/microphones.py`, `medquill/tools/download_model.py` | Mic selection; Hugging Face model download helper |
| `eval_sets/rx_cases.json`, `eval_sets/rx_cases_heldout.json`, `eval_sets/rx_cases_private.json` | Prescription test consultations with marked answers: 4 synthetic tuning cases; 4 **held-out** cases never tuned on (the fair test); the user's real sessions 2 + 6 (private, git-ignored) |
| `eval_sets/consultation_test_script.txt`, `_2.txt` | Scripts the user reads aloud to test the app (hypertension one; typhoid one) with the expected review-screen result |
| `models/llm/` | `llama.cpp/llama-b11457/` (CPU build, 44 MB), `Qwen3.5-2B-Q4_K_M.gguf` (1.28 GB, used by `--llm`), `Qwen3.5-4B-IQ4_XS.gguf` (2.48 GB, kept for comparison — user decides later). Git-ignored |
| `eval_sets/` | `fleurs_urdu/` (30 FLEURS clips), `urduspeech_codeswitched/` (30 UrduSpeech benchmark clips), both CC-BY-4.0 and in git. `own_voice_medical/` and `own_voice_medical_2/` = the user's own recordings, **private, git-ignored** |
| `models/omni-urdu-ft/` | **Current model = Round 8 V15** (installed 2026-11-17; `model.int8.onnx` 365,114,992 bytes + `tokens.txt`). Git-ignored |
| `models/omni-urdu-ft-round6/` | Round 6 model (was current 2026-11-02 .. 11-17; model name `omni-ft-round6`). Rounds 4, 5 likewise in `-round4/`, `-round5/` |
| `models/omni-urdu-ft-round3/` | Round 3 model kept as backup/comparison (model name `omni-ft-round3`) |
| `models/omni-urdu-ft-round2/` | Round 2 model kept for comparison (model name `omni-ft-round2`). Both aliases in `medquill/asr/engine.py` are uncommitted/local |
| `models/speaker/` | TitaNet-Small speaker model for `medquill/asr/speakers.py` (auto-downloaded) |
| `docs/report/Urdu_Medical_ASR_Training_Report.pdf` | 7-page PDF progress report (charts, datasets, results). Untracked; its build script was a temp file and is gone |
| `docs/report/Urdu_Medical_ASR_Round4_Report.pdf` | 3-page Round 4 report (2026-10-21): WER bars R3 vs R4, Kaggle term/English-speech results, Doctor/Patient labels + speaker-model chart. Rebuild: `.venv-linux/bin/python docs/report/build_round4_report.py` (WeasyPrint, SVG charts, numbers hard-coded from docs). Untracked |
| `results/` | Benchmark transcripts (git-ignored). Some old files use outdated names (`urdu__*`, `urdu_cs__*`) |

Model names in `medquill.asr.engine.load_asr`: `omni-ft` (current fine-tune), `omni-ft-round2`, `omni`
(stock, writes Hindi), `omni-urdu` (stock + Hindi→Urdu rules), plus older MedASR/Whisper/Parakeet/Dolphin options.
The Whisper LoRA adapter and `whisper-turbo-urdu-ft` option were removed (adapter folder deleted).

## 5. Training history

All rounds: full fine-tune of `ilhanemirhan/omniASR_CTC_300M` (HF Wav2Vec2ForCTC port of
`facebook/omniASR-CTC-300M`; its `vocab.json` is identical to the sherpa-onnx `tokens.txt`), conv
front-end frozen, CTC, fp16, 16 clips per optimiser step, best epoch by validation CER, export to
ONNX + dynamic int8 (MatMul only). Each run first checks the HF port against Meta's official int8
ONNX (4.7–10.9% char difference = OK).

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| Real UrduSpeech clips (Std / CS / EngPk) | 500 (175/250/75) | 2,000 (1,000/800/200) | 8,000 (4,000/3,200/800), 1,503 health-related first | same 8,000 |
| Real audio | 0.56 h | 2.24 h | 13.12 h (~4.8 GB downloaded, 1.5 GB at 16 kHz) | 13.12 h |
| Clip length | 1–10 s | 1–10 s | 1–20 s | 1–20 s |
| Synthetic medical speech | – | – | 2,500 sentences (127 terms), MMS Urdu TTS (~3.5 h est.) | 5,000 Urdu-voice + 1,500 English-voice (264 terms, 28 held out) |
| Real English medical speech | – | – | – | 269 train + 150 test (only 419 pass quality ≥ 3.5) |
| Epochs / LR / augmentation | 5 / 3e-5 / – | 5 / 3e-5 / – | 4 / 5e-5 / speed 0.9–1.1 + noise | same, batch 2 × 8, ~3,696 steps |
| Where the model is now | deleted | `models/omni-urdu-ft-round2/`, GitHub release **v1.0** | `models/omni-urdu-ft-round3/`; Kaggle Version 2 output | `models/omni-urdu-ft/` (current); Kaggle **Version 3** output incl. full model `omni-urdu-ft-hf/` |

The selections are deterministic (seed 42): replaying `sample_mix` from each script version gives
the exact clips/hours above (round 2 code = commit `14e8f86`, round 3 = `5a62c06`).

## 6. Results (medquill/evaluation/benchmark.py, WER / CER)

| Test set | Stock `omni` | Stock + rules `omni-urdu` | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | **Round 6** |
|---|---|---|---|---|---|---|---|---|
| Own voice set 1 (15 medical sentences) | 28.7 / 30.1 | 24.6 / 23.7 | – | 21.1 / 10.4 | **8.8 / 4.1** | 9.4 / 4.2 | 6.4 / **2.7** | **5.8** / 4.7 |
| Own voice set 2 (13 new sentences) | 37.2 / 36.7 | 31.4 / 30.5 | – | 27.6 / 16.6 | 13.5 / 7.7 | 10.3 / 4.6 | 9.6 / **4.5** | **8.3** / 5.7 |
| UrduSpeech code-switched (30 clips) | 61.7 / 46.4 | 58.0 / 42.6 | 41.3 / 24.3 | 39.2 / 23.1 | 38.7 / 21.9 | **35.8** / 21.0 | **34.2 / 20.8** | 35.1 / 21.5 |
| FLEURS formal Urdu (30 clips) | 96.9 / 81.5 | **34.6 / 12.1** | 33.1 / 18.0 | 32.6 / 15.9 | 35.7 / 17.3 | 35.1 / 17.4 | 34.4 / 18.6 | **32.5 / 15.6** |

**Round 5 installed as `omni-ft` on 2026-11-01** (accuracy = 100 − mean WER of the 4 sets: stock 43.9%, rules 62.9%,
R2 69.9%, R3 75.8%, R4 77.4%, R5 78.9%, R6 79.6% (installed 2026-11-02; R5 in `models/omni-urdu-ft-round5/`),
**Round 8 V15 82.9% (installed 2026-11-17; R6 in `models/omni-urdu-ft-round6/`): FLEURS 28.2 / 14.4, own voice 1
5.8 / 3.5, own voice 2 4.5 / 3.2, UrduSpeech 29.9 / 20.1, YouTube held-out 10.4 / 6.0 (R6 14.7); table in §13.000000.** R6 caveat: on own voice set 1 it writes some English medical terms in Urdu script (hypertension → ہئپرٹینشن, palpitation), CER 2.7 → 4.7, English kept 91.4 → 85.7 (set 2: 67.5 → 75.0). R5: R5 wins 3 of 4 sets but English kept on set 2 fell 72.5 → 67.5%, set 1 83 → 91.4%).
Round 4 is in `models/omni-urdu-ft-round4/` (`omni-ft-round4`), results `*__omni-ft-round4.txt`. Earlier: round 4 installed as `omni-ft` because it wins 2 sets, ties FLEURS, loses ~1 word on set 1. English kept:
set 1 83%/83%, set 2 62.5% → 72.5%. Round 4 Kaggle log (stock → R4): trained terms exactly right 0 → 89%;
28 unseen terms 5 → 16% (CER 58.8 → 10.9%); real English medical speech WER 39.3 → 23.7%; int8 on its 30
benchmark clips WER 41.4% (different clips from eval_sets/). `results/*__omni-ft.txt` = round 4,
`*__omni-ft-round3.txt` = round 3.

- English words kept (own voice set 1): 0% → 20% → 51% → **83%**.
- Round 3 Kaggle run: unseen synthetic medical sentences, medical terms exactly right **0% → 89%**
  (same TTS voice as training, so optimistic). Validation WER 57.3% → 34.9%.
- Round 3 writes **no Devanagari** on any test set. Speed: RTF 0.20–0.30 on the laptop CPU.
- Remaining errors: near-miss spellings of trained terms on a real voice (asparin, proponin, headic),
  terms never trained on (pericarditis, colchicine — added to round 4), dropped aspiration in Urdu
  (کھانسی → خانسی), FLEURS formal Urdu slightly worse than the rules pipeline (loanwords written in English).

## 7. Round 4 (DONE 2026-10-19, Kaggle Version 3)

Committed and pushed as `3a1ef9f`. Changes vs round 3:
- `medquill/dataset/medical_sentences.py`: 264 terms; Urdu templates (MMS Urdu voice reads Urdu-script spelling, label
  keeps English) + English templates (MMS English voice `facebook/mms-tts-eng`); 28 held-out terms.
- Data: 8,000 UrduSpeech clips (same selection logic as round 3) + 5,000 Urdu-voice + 1,500 English-voice
  synthetic sentences + up to 2,000 real English medical clips from the Kaggle dataset
  **`paultimothymooney/medical-speech-transcription-and-intent`** (must be attached as input; quality ≥ 3.5).
- Reports before/after on: real benchmark, synthetic seen terms, 28 unseen terms, real English medical speech.
- Saves the **full model** `omni-urdu-ft-hf/` (~1.3 GB) in the output; if a previous `omni-urdu-ft-hf`
  is attached as input, training continues from it (`find_previous_model`). The int8 ONNX cannot be
  trained further, so round 4 starts from the base model.
- Batch 2 × grad-accum 8 (batch 4 ran out of T4 memory with 20 s clips); OOM fallback halves again.
- Estimated ~4 h of GPU (download ~1 h, TTS ~25 min, training ~2 h).

**How to launch it for the user** (they asked Claude to do it):
1. Check quota: `.venv-linux/bin/python -c "from kaggle.api.kaggle_api_extended import KaggleApi; a=KaggleApi(); a.authenticate(); print(a.quota_view())"`.
   As of 2026-10-19: 0 of 6 h used, next reset 2026-10-24 00:00 UTC.
2. Recommend the user first adds a Hugging Face read token as Kaggle secret `HF_TOKEN`
   (Add-ons → Secrets) to avoid HF 429 rate limits; the script reads it automatically.
3. Build a folder with `kernel-metadata.json` + a one-cell `.ipynb` containing `medquill/training/train_omni_kaggle.py`:
   `{"id": "danyalahmad69/notebooka64f9ecece", "title": "notebooka64f9ecece", "code_file": "<file>.ipynb",
   "language": "python", "kernel_type": "notebook", "is_private": true, "enable_gpu": true,
   "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
   "dataset_sources": ["paultimothymooney/medical-speech-transcription-and-intent"], "kernel_sources": []}`
   then `.venv-linux/bin/kaggle kernels push -p <folder>`. This creates and runs a saved version (Version 3).
4. Verify with `kaggle kernels status` and the output listing. When complete, fetch
   `omni-urdu-ft/model.int8.onnx` + `tokens.txt` (see §9 for reliable download), install as `models/omni-urdu-ft/`
   (move the round-3 model aside first), then benchmark all four test sets and compare with §6.

**2026-10-19:** Claude pushed round 4 by mistake (notebook Version 3, after the user only said the
HF_TOKEN secret was added); the user said not to launch it and cancels it on the Kaggle website. Later the
same day the user said "go for round 4"; Version 3 had not been cancelled, so it was **kept running as
the round 4 run** (pushed ~16:02 PKT, ~64 min GPU used when confirmed). Next push becomes Version 4;
always wait for an explicit "start" before pushing. There is no CLI cancel (`cancel_kernel_session` needs a session id the API does not expose);
to stop a run use the notebook page → Cancel. Version 3 completed 19:06 PKT (run 3 h 5 min, 2 h 39 min
GPU quota; ~3 h 20 min left until reset 2026-10-24). Output: `omni-urdu-ft/` (int8 + tokens),
`omni-urdu-ft.zip`, **`omni-urdu-ft-hf/`** (config, model.safetensors, preprocessor_config, vocab).
The log said **"No HF_TOKEN secret found"** (160 HF 429 waits): the secret was not in the account at all.
The user then added `HF_TOKEN` via Add-ons → Secrets in the notebook editor (19:3x PKT); verify the next
log says "Using HF_TOKEN from Kaggle Secrets". Download of the 365 MB int8 took ~22 min with the
resume loop (8 retries).

Later on 2026-10-19 the user clicked **Save Version** in the editor to "save" the model, which started
**Version 4** (a full new run from the base model); it was cancelled within minutes (no GPU quota used).
Version 4 is now the notebook's latest version and has no output, so API output listings must ask
for Version 3 explicitly: `ApiListKernelSessionOutputRequest(... version_label="v3")` (labels "3"/"version-3"
give 404). Verified: Version 3 still has all 7 files, model.safetensors = 1,302,036,744 bytes.
Tell the user: Save Version always starts a run; outputs of saved versions persist on their own.

**Round 5:** attach the Version 3 output as an input (`kernel_sources: ["danyalahmad69/notebooka64f9ecece"]`
in kernel-metadata, or Add Input → Your Work) so `find_previous_model` continues from `omni-urdu-ft-hf/`.
Check that a run's own output being its input works (otherwise publish the output as a dataset first).

Offered but not accepted yet: split round 4 into a CPU-only data-prep run + a GPU train-only run to save quota.

## 8. Datasets and licences

| Dataset | Link | Licence | Use |
|---|---|---|---|
| UrduSpeech (ASLP-lab, 156 h, subsets US-Std / US-CS / US-EngPk; `corpus/` and hand-corrected `benchmark/`) | https://huggingface.co/datasets/ASLP-lab/UrduSpeech (arXiv:2605.17846) | CC-BY-4.0 | training, validation, code-switched test |
| Meta MMS TTS Urdu / English | https://huggingface.co/facebook/mms-tts-urd-script_arabic, https://huggingface.co/facebook/mms-tts-eng | CC-BY-NC-4.0 | synthetic speech → models trained with it are non-commercial |
| Google FLEURS (ur_pk) | https://huggingface.co/datasets/google/fleurs | CC-BY-4.0 | test only |
| Medical Speech, Transcription, and Intent (Figure Eight, ~8.5 h English) | https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent | no explicit licence | round 4 training only, do not redistribute |
| Base model Omnilingual CTC 300M | https://huggingface.co/facebook/omniASR-CTC-300M | Apache-2.0 | |

UrduSpeech layout: `corpus/<subset>/<short|long>/<category>/<category>_final_transcription.jsonl` +
`audio/<Audio_Clip>`; benchmark: `benchmark/US-benchmark-*/<short|long>/<CAT>/clean_transcription.jsonl`
(`ground_truth` field). Audio extensions are mixed case (`.wav`/`.WAV`); numbers in JSONL are sometimes strings.
Labels are normalised: lowercase English, drop Urdu diacritics, punctuation → space.

## 9. Gotchas learned the hard way

- **HF xet backend stalls** on many small files → script sets `HF_HUB_DISABLE_XET=1`, progress bars off, timeouts.
- **HF 429 rate limit** when downloading thousands of clips anonymously → HF_TOKEN secret on Kaggle.
- **Gradient checkpointing fails** with Wav2Vec2 on Kaggle's transformers/torch ("different number of tensors saved") → disabled.
- transformers 5 removed `warmup_ratio` and `evaluation_strategy` (script handles both).
- The Kaggle "before" metric was once measured after an OOM retry (fixed: baseline measured once).
- **Browser downloads of the 365 MB model from Kaggle often fail.** Reliable method: get signed URLs via
  the Kaggle API (`ApiListKernelSessionOutputRequest`, `kernels_api_client.list_kernel_session_output`)
  and download with `curl -fsSL --http1.1 -C -` in a resume loop with the known file size; refresh the URL on 403.
  Only **saved versions** are reachable by API (not draft sessions).
- Do not `pkill -f` a pattern that matches your own shell command.
- `indic-parler-tts` was rejected: it pins transformers 4.46.1 and is gated/slow. `edge-tts` returned 403.
- Terminals **and VS Code** render mixed Urdu/English left-to-right, which scrambles word order and
  confuses the user (said so 2026-10-19). Show such text with `python -m medquill.tools.show_urdu <file or folder>`
  → `urdu_view.html` (git-ignored) shown in VS Code with the installed Live Preview extension
  (ms-vscode.live-server; open file → Show Preview; `--browser` for Firefox). RTL lines, Naskh font,
  English in blue; Nastaliq leaves gaps, e.g. آدھی. In chat,
  keep mixed Urdu/English examples few and short.
- The int8 ONNX export cannot be used to continue training; only `omni-urdu-ft-hf/` (round 4+) can.
- **`pgrep -f`/`while pgrep ...` loops match their own bash command line** → a "wait until download ends"
  loop never ends (cost an hour on 2026-10-22). Wait on a background task's completion instead, or use `pgrep -x`.
- **Testing must not clash with the user's servers** (8765, 3000): use `medquill/app/server.py --port 8799` and
  `DATA_DIR=<scratch> ASR_URL=http://127.0.0.1:8799 npx next start -p 3005`, and stop them afterwards.
  Killing `medquill/app/server.py` used to orphan `llama-server` (several GB RAM): now fixed (PR_SET_PDEATHSIG),
  but check with `pgrep -af "llama-server -m"` after tests.
- `PR_SET_PDEATHSIG` is tied to the starting **thread**: start `LocalLLM` from the main thread only.
- A `subprocess` stderr PIPE that nobody reads fills up and blocks the child (llama-server) → log to a file.
- After changing a Python file the **user must restart `medquill/app/server.py`** (a stale server once crashed the
  live page: missing `diet` field). The web app normalises old/new `/extract` answers (`lib/asr.ts`).
- Next.js 16: Cache Components on → DB reads need `await connection()` inside `<Suspense>`; `params`/
  `searchParams` are Promises; `usePathname` needs a Suspense boundary; read `web/node_modules/next/dist/docs/`.
- Browser audio: create/resume the `AudioContext` on the click, before `getUserMedia` resolves, or it stays
  suspended (voice registration recorded nothing).
- No headless Chrome; `firefox --headless --no-remote --profile <tmp> --window-size=W,H --screenshot out.png URL`
  works for visual checks (Brave flatpak headless hangs).
- Internet is slow (~350–650 KB/s ≈ 1.2–2 GB/hour); disk had ~14 GB free (2026-10-22).

## 10. Pending tasks

1. **Nothing is committed since `3a1ef9f` (round 4).** All web/prescription/LLM work and round-5 prep
   are local (see `git status`). Ask before committing/pushing; never commit `models/`, `web/data/`,
   `voices/`, private tests. Decide with the user what to commit.
2. **YouTube real-speech dataset — in progress, see §13.0.** Download continues (315 h; medicine videos +
   ~1,190 previously bot-blocked videos + rest of the 3 h/channel cap). Labelling is the bottleneck: Gemini 3.8
   Flash overloaded since 2026-10-26 + one content-refused batch; 21.5 h labelled. After each labelling day: scan
   new labels (English words in Urdu script, new Urdu variant spellings, English vs dictionary — §13.6/§13.6d).
3. **Round 5 speech training (prepared, not run):** train when ~50–70 h of YouTube speech are labelled
   (later than planned because of the Gemini overload). `medquill/dataset/medical_sentences.py` now has BRANDS (264), PK_TESTS (104),
   DOSES, DIET (729 distinct terms; §13.6d). Also planned for Round 5 data (zero budget): free edge-tts Pakistani
   voices (ur-PK-AsadNeural / UzmaNeural, tested OK; Bash needs no sandbox for its websocket) with the new terms,
   clips checked by Gemini/omni-ft before use; free voice cloning on Colab (F5-TTS/XTTS, Hindi mode) — not started. Kaggle fetches `medquill/dataset/medical_sentences.py` from GitHub raw
   → **must be pushed first (ask)**. `medquill/training/train_omni_kaggle.py` has `load_youtube_speech` (SETTINGS
   `YOUTUBE_MAX_HOURS`, `YOUTUBE_TEST`; dry-run locally OK). Upload `data_yt/dataset` (clips/, clips.jsonl,
   labels.jsonl; ~2.5–4 GB) as a **private** Kaggle dataset (ask; slow internet ≈1.5 GB/h) and attach it, plus
   Version 3's `omni-urdu-ft-hf` (continue training). SETTINGS still round-4 values (EPOCHS 4, LR 5e-5) →
   consider 2–3 epochs, LR 3e-5. Kaggle quota 30 h/week (`kaggle quota`; earlier noted as 6 h, wrong), resets Fridays 00:00 UTC (next 2026-10-31; ~25 min
   used by the Gemma test). Only on an explicit "start it".
   Real-use speech errors worth training on: brand names in Urdu script (Risek came out "رئضک"),
   "ملیگرام"/"بیپی" written joined, "دپیر" for دوپہر.
4. **Fine-tune a small extraction/labelling model** (user's idea, 2026-10-22, from a CyberQwen QLoRA page):
   generate synthetic consultations with exact labels from `medquill/dataset/medical_sentences.py` + ASR-style noise,
   QLoRA Qwen3.5-0.8B/2B on Kaggle T4, export GGUF, compare with `medquill/evaluation/benchmark_rx.py`. Proposed, not started;
   the user has not said yes yet.
5. Decide which LLM files to keep (2B used by `--llm`; 4B only for comparison, 2.5 GB).
6. Publish round 4 as GitHub release v2.0 (non-commercial, MMS-trained); delete old round 2/3 model
   folders when the user agrees.
7. More real test consultations (two speakers, the user's friends/family) for `rx_cases_private.json`
   and Doctor/Patient label testing; the held-out set has only 4 cases.
8. Possible app work: mobile client using the same API; LLM sentence labels shown as "AI suggestions";
   cross-language duplicate advice ("پورا آرام کریں" + "rest" in `--llm-write` mode).

## 11. Useful commands

```bash
cd ~/Desktop/transcription
# --- run the app (two terminals) ---
.venv-linux/bin/python -m medquill.app.server --llm     # speech server + Qwen3.5-2B sentence labels (port 8765)
.venv-linux/bin/python -m medquill.app.server           # ...rules only (no LLM)
cd web && npm run dev                          # website http://localhost:3000 (npm run build && npm start = faster)
# --- tests ---
.venv-linux/bin/python -m medquill.evaluation.benchmark_rx --cases eval_sets/rx_cases_heldout.json rules labels:models/llm/Qwen3.5-2B-Q4_K_M.gguf
.venv-linux/bin/python -m medquill.prescription.rules         # rules demo
.venv-linux/bin/python -m medquill.tools.show_urdu eval_sets/consultation_test_script_2.txt --browser
cd web && npx tsc --noEmit && npx eslint . && npx next build
# --- the user's simple commands (docs/COMMANDS.txt explains everything for the user) ---
./progress.sh        # starts download + labelling if not running, opens the progress page (status box on top)
./app.sh             # starts medquill/app/server.py --llm + web (npm run dev), opens http://localhost:3000; ./app.sh stop
./label.sh           # labelling in the foreground (stops the background loop), tries every 2 min, Ctrl+C
# --- YouTube dataset (§13) ---
./run_dataset.sh                               # start download + Gemini labelling in the background (detached)
./run_dataset.sh stop                          # stop both
.venv-linux/bin/python -m medquill.dataset.youtube stats    # hours per channel: downloaded / labelled / accepted
.venv-linux/bin/python -m medquill.dataset.youtube view && firefox data_yt/dataset/index.html
# --- speech model ---
.venv-linux/bin/python -m medquill.app.live_transcribe --model omni-ft
.venv-linux/bin/python -m medquill.evaluation.benchmark eval_sets/urduspeech_codeswitched --models omni-ft
.venv-linux/bin/kaggle kernels status danyalahmad69/notebooka64f9ecece
```

## 12. Web app + prescription draft (built 2026-10-21 … 10-23)

### 12.1 What the user has
A Next.js app (`web/`) + the Python speech server (`medquill/app/server.py`). Everything offline on the laptop.
- **Screens** (from the user's wireframes `~/Downloads/Web application · user flow.png`, `Mobile application · user flow.png`):
  dashboard (patient picker + Start, "Waiting for you" unfinished list, recently saved), new consultation
  (patient search/register, microphone, Doctor/Patient switch), live consultation (fits one screen; live
  transcript with labels + term chips, mic level, "Detected so far", Pause/Resume/End), review (patient card,
  vitals with BMI, all prescription sections editable, Undo toast, "Will save …", Detect again), saved screen,
  session page (audio player, click a line to play, transcript "never printed"), sessions history (live search),
  patients list/detail/new, settings (voice, labels, mic, slip header/footer), register voice (30 s passage),
  printable **A4 OPD slip** `/print/[id]`. Mobile width → bottom tab bar.
- **UX rules the user gave (2026-10-22):** a pasted list of UX laws (Hick, Fitts, Doherty, Peak-end, …): one
  primary action per section, ≥44 px targets, immediate feedback, undo instead of confirm, visible progress.
- **Slip** modelled on a Tahir Heart Institute parchi photo the user sent: clinic header, slip no, patient
  ID/name/city/gender-age/phone/doctor/visit date, last visits, vitals table (B.P, Pulse, Temp, R.R., Height,
  Weight, B.M.I), two columns Investigations/Diagnosis | Prescription ℞, signature (doctor name + title), footer.
  Clinic/doctor/footer come from Settings (never copy the real hospital's details). **The transcript is never
  printed** (user's rule); it stays in the DB + audio for later. Fits one A4 page (print height 262 mm).
- **Data:** SQLite `web/data/app.db` (`lib/db.ts`, migrations run automatically): `patients` (id = printed
  patient ID 000123, name, phone, gender, birth_year, city), `sessions` (status recording/draft/saved,
  patient_id, vitals JSON, labels, model, duration, stream offset), `utterances` (role, text, terms, times),
  `rx_items` (kind ∈ complaint/finding/diagnosis/medicine/test/diet/lifestyle/followup/advice/suggestion,
  name, detail, included), `settings`. Audio: `web/data/audio/session_<id>.pcm` (16 kHz 16-bit, served as WAV).
  Sections are defined once in `web/lib/rx.ts`.
- **Flow:** browser AudioWorklet → 16 kHz chunks → `/api/sessions/[id]/stream/[sid]/audio` (appends PCM,
  forwards to asr_server, stores lines) → End → `/api/sessions/[id]/end` → `/extract` full → `rx_items` → review.

### 12.2 Prescription draft — how it works now
- **Rules (`medquill/prescription/rules.py`) always run** and supply medicines (+dose/timing), tests, complaints,
  diagnoses, vitals, patient requests, and rule-found findings/diet/lifestyle/follow-up.
- **With `--llm` (default model Qwen3.5-2B):** `asr_server` labels every Doctor sentence in a background
  queue *during* the consultation (`llm_extract.label_sentences`, enum JSON: medicine/test/finding/diet/
  lifestyle/followup/advice/question/other, cached). At End, `add_labelled` adds the doctor's own sentences
  labelled finding/diet/lifestyle/followup that the rules missed ("advice" is ignored: it caused most wrong
  additions). Draft ready ~0.1 s after End (live-paced test). The model cannot invent text.
- `--llm-write` = old mode: the model writes its own draft (`llm_extract.extract` + `combine`), ~70 s with 4B.
- `llama-server` is started from asr_server's main thread at startup, dies with it, logs to
  `models/llm/llama-server.log`, restarts itself if it died (`ensure_running`).

### 12.3 Measurements (`medquill/evaluation/benchmark_rx.py`, 4 held-out consultations; F1 / precision / recall)
| Method | F1 | P | R | Time | RAM |
|---|---|---|---|---|---|
| First rules (tuning set) | 0.72 | 0.97 | 0.57 | instant | – |
| Improved rules | 0.79 | 0.88 | 0.72 | instant | – |
| **Rules + Qwen3.5-2B sentence labels (current `--llm`)** | **0.84** | 0.81 | 0.87 | 1.0 s/sentence during consultation | 2.2 GB |
| Rules + Qwen3.5-4B sentence labels | 0.83 | 0.78 | 0.90 | 2.6 s/sentence | 3.3 GB |
| Rules + Qwen3.5-4B writing (`--llm-write`) | 0.85 | 0.77 | 0.95 | ~70 s after End | 3.8 GB |
| Rules + Qwen3.5-2B writing | 0.69 | 0.56 | 0.90 | 34 s | 2.4 GB |
| Qwen3.5-0.8B writing alone (tuning set) | 0.21 | | | 50 s | 1.6 GB (deleted) |
Model writing speed on this CPU: 2B ~11 tok/s out, ~50 tok/s prompt; 4B ~5 / ~25 tok/s. AirLLM rejected
(streams layers from disk to save GPU memory → slower). Gemma 4 E2B/E4B not tested (3–5 GB).

### 12.4 Real tests by the user
- Session 6 (back pain, real speech): rules now get Panadol, Cream, Thyroxine "once a day", X-ray, walk,
  follow-up, specialist. Session 7 (test script 1): all right except **Risek** (ASR wrote "رئضک"; not
  guessable safely). A bug that put Risek's corrected dose "40 mg" on Concor was fixed: a dose correction is
  only carried back when the sentence starts with "نہیں/بلکہ/یعنی".
- The user often reads both roles alone without pauses → all lines "Doctor", long lines. Ask for two
  speakers and a pause after each line.

### 12.5 How the user runs it
Terminal 1: `.venv-linux/bin/python -m medquill.app.server --llm` (wait for "speech server ready"); terminal 2:
`cd web && npm run dev`; open http://localhost:3000 (Firefox). Restart the speech server after any Python
change (Ctrl+C, then start again). Print: "Save as PDF", A4, untick "Headers and footers".
The user is not a developer: give exact steps, one terminal command per step, and explain in plain words.

### 12.6 UI pass (2026-12-27, checked page by page in headless Brave)
- Vitals boxes on Review showed sample numbers (120/80, 72, 98.6) as placeholders; they looked like measured
  values. Now they show units only (mmHg, /min, °F, kg).
- A draft session's page led with "Print or save as PDF"; now "Review and save" is the main button and
  "Print draft" is secondary.
- Dashboard "Waiting for you": empty consultations (nothing recorded) say so and have a one-click Discard;
  unfinished recordings show "N lines so far" instead of 0:00.
- Durations read 0:28 / 3:01 instead of 00:00:28.
- Next.js dev badge turned off (`devIndicators: false`); it covered the model-status line in the sidebar.
- Web app renamed to **MedQuill** (sidebar, browser tab, web/README).
- Next.js upgraded 16.4.2 → 16.5.3 (fixed 7 Next.js security advisories); `npm audit` reports 0 vulnerabilities.
- Visual redesign (same day): teal brand colour (#0d9488) on cool-grey surfaces, Inter font (bundled via
  @fontsource-variable/inter, works offline), lucide-react icons, soft card shadows, initials avatars.
  Sidebar has the MedQuill logo, a "New consultation" button and a status card. Dashboard has a greeting,
  4 stat cards, the start card and the waiting list side by side. Tokens live in web/app/globals.css and
  shared pieces (buttons, Panel with icon, Avatar, EmptyState, StatusPill) in web/components/ui.tsx.
  Transcript text uses Inter for English words and Nastaliq for Urdu. The printed slip stays black and white.


### 12.7 Accessibility fixes (2027-01-01, measured on every page in headless Brave, desktop + phone)
- Contrast (goal 4.5:1, WCAG AA): `--accent` #0f766e (was #0d9488, white text 3.7 -> 5.5), `--ink-3` #5f6b7e
  (3.1 -> 5.4 on white), `--warn` #9a4a06 (3.4 -> 5.0 on its tint), also darker `--ok` #13703a and `--rec` #c9252d.
  The recording dot on the dark pill uses red-400.
- All buttons, links and fields are at least 44 px (speaker choice, remove x, Edit text, text links were 32-40).
- Urdu lines starting with an English word ran left to right. Direction now comes from `textDir()` in
  `web/lib/format.ts` (any Urdu letter -> rtl), not `dir="auto"`; `.urdu` uses `unicode-bidi: isolate`.
- HCI semester-project deck (HCI only, no computer graphics): https://claude.ai/artifact/1yp1xmvRUsWsdjSCBPWDfR


## 13. YouTube real-speech dataset (built 2026-10-23 … 10-26)

### 13.0000000 CURRENT STATE (updated 2026-11-30 20:15 PKT) — read first

**Model:** V15 installed as `omni-ft` (82.9% accuracy, YouTube held-out 10.4 WER); R6 kept as `omni-ft-round6`.
Details in §13.000000 below.

**ALL STOPPED 2026-12-02 ~17:55 PKT (user: "stop everything"); lid/power settings restored (suspend / balanced).** Run of 12-02 15:36–17:55: +2,033 clips (~6.8 h) -> labels_preview.jsonl 15,203 clips = 51.8 h. Still unlabelled: 9,142 clips = 31.6 h, of which 8,856 (30.6 h) are set-aside clips in blocked.jsonl (no new clips left). 101 requests used on 12-02; 86 x 503. (Numbers in the bullets below are from 11-30.)

**Plateau check (2026-12-27, user: "not improving anymore, check it and tell what we can do"):** V15 error analysis
(scripts in scratchpad, not kept): ~16-31% of remaining word errors are script swaps (English word in Urdu letters or
reverse: FLEURS 40/246, UrduSpeech 54/173, YouTube 125/639); YouTube errors are a long tail (410 distinct pairs, top:
ہیں/ہے, کی/کے, digits vs number words 10/دس, پتا/پتہ). Gemini drafts vs hand-corrected YouTube refs: WER 3.7 (V15 10.4),
so label noise is not yet the ceiling there. Training used only 4,000 of ~57k usable human-labelled UrduSpeech clips
(TRAIN_CLIPS); mask_time_prob 0.05, mask_feature_prob 0; LR plan 3e-5 -> 0 finished. Test sets are tiny (own voice = 4
files, FLEURS/UrduSpeech 30 clips). Suggestions given to the user (none started): bigger/fairer test set, consistent
label conventions (digits, spelling variants), much more UrduSpeech (human labels), stronger SpecAugment, new data
(preview labels 51.8 h), optional 1B model test.

**Labelling with gemini-3-flash-preview (run 2026-11-30 15:25–20:10, details §13.5):**
- Gemini 3.8 Flash has answered only 503 "high demand" since 11-21, so labelling was switched to **gemini-3-flash-preview** (benchmark WER 13.0% vs 3.8 Flash 17.1%). `youtube_dataset.LABEL_MODEL = "gemini-3-flash-preview"`; its labels go to **`data_yt/dataset/labels_preview.jsonl`**, NOT labels.jsonl, and nothing that trains/uploads reads that file. The user wants to **recheck them before any training**.
- Result: **labels_preview.jsonl 13,170 clips = 45.0 h**; labels.jsonl unchanged at 165,436. **Still unlabelled: 11,175 clips = 38.4 h** (part of them are older batches set aside in blocked.jsonl; they are retried later in smaller groups).
- Batches of 250 (500 was cut off). About 1 answer in 4 still ends with finish reason MAX_TOKENS (the model spends ~65k output tokens thinking) -> batch set aside after 2 tries; no clips lost. If it wastes too many requests: smaller batch (100–150) or a thinking limit (re-run the 30-clip benchmark first, since that changes the benchmarked setup).
- From ~19:30 the preview model was also mostly 503 "high demand" in the evening (35 of 37 requests 19:24–20:06). Keys 3 and 4 hit the 20/day limit on 11-30; requests per key reset at ~12:00–13:00 PKT. 503s do not count against the limit.
- 255 English words written in Urdu script found in the preview labels were added to `vocab/urdu_script_english.txt` and labels_preview.jsonl was re-run through `to_english(raw)` (263 labels changed). Channel "صحتك فى خمسة" (Egyptian Arabic) added to EXCLUDE.
- **Recheck page:** `./review_preview.sh` -> http://localhost:8772 (keyboard only: Enter = correct, E = fix, R = reject, Space = play, Left = replay, Up = back). Decisions in `data_yt/dataset/preview_review.jsonl` (last row per clip wins). **So far 16 checked, all correct.** Noted change list (user's batch-corrections rule): #1 مینیئرز -> Meniere's (already applied at the user's request).
- Download: exits at once, every listed video is done/failed/capped; a new YouTube search is needed for more audio (~12 GB free).

**To continue:** `./progress.sh` (starts labelling in the background) + `./awake.sh`; `./review_preview.sh` for checking. Stop: `./run_dataset.sh stop`, then kill leftover label.sh / awake.sh by PID. To stop awake.sh cleanly, kill its `sleep infinity` child so its trap restores the lid/power settings. `pkill -f` run from a shell whose own command line contains the pattern kills that shell too.

**Dataset (`medquill/dataset/youtube.py stats`, 2026-11-21; labelling numbers above are newer):** train 7,255 videos, 183,292 clips, 640.2 h audio,
556.1 h labelled, 438.1 h accepted; test 320 videos, 6,489 clips, 24.2 / 23.1 / 14.9 h. Audio on disk 8.56 GB.
labels.jsonl 164,905 rows vs clips.jsonl 189,781 -> **~24,900 new clips (~64 h) waiting for Gemini labels**
(20 requests / key / day, keys reset 12:59 PKT -> several days). **Disk: 3.9 GB free (92%)** — free space before
any further download.

**What happened 2026-11-20 → 11-21** (user: "download youtube videos that have patient and doctor consultation
audios" + "as much medicine, test, illness / condition names as possible"; full log in §13.000000 step 1):
- Term search 4 (`term_queries_4()`, 505 searches: 55 diseases ×2 wordings, symptoms, all brands "dosage",
  all PK tests "kab karwana chahiye") added 759 videos -> downloaded 62.6 h of new speech overnight.
- Consultation search (`consult_queries()`, 28 searches, `consult_find`): 287 title matches, 172 checked for two
  voices, 32 TWO+ (mostly news / English OSCE / talk shows). User approved 7 (`consult_add`): 3 Urdu psychiatry
  OSCE role plays (Essentials of Psychiatry: OCD, delirium, cognitive distortions), Dr Ehsan + Dr Sakina live PTV
  calls, knee-replacement physio session, Dr Hira Waseem therapy = 514 clips, 1.57 h. Now 18 consult videos total.
- Code fixes in medquill/dataset/youtube.py: `\\b` regex typos (hindi never excluded, "calls" never matched); widened
  CONSULT_TITLE / MEDICAL_TITLE; `count_speakers` skips a segment on a TitaNet ONNX RuntimeError (crashed
  consult_find once); `download()` writes 0-clip videos (music / slideshows) to failed.jsonl "no speech".
- New CLI: `medquill/dataset/youtube.py consult_find` (search + check, adds nothing) and `consult_add <ids>`.
  Resume a check without re-searching: `python -c "import youtube_dataset as y; y.consult(add=False)"`.

**Next steps (ask the user first for each):**
1. Restart labelling for the remaining ~38 h (`./progress.sh` + `./awake.sh`), still with gemini-3-flash-preview into labels_preview.jsonl.
2. User rechecks the preview labels (`./review_preview.sh`). When the user says the check is done: write a merge of labels_preview.jsonl + preview_review.jsonl into labels.jsonl. Fixed text must survive `normalize_labels()`, which works from `raw`, so put the fix in `raw` too. Leave out rejected clips and excluded channels. Show the numbers before writing.
3. Then: part 2 data upload (`./upload_data.sh`) + a new training round (`./train.sh` only on "start it").
4. Re-run app tests with V15 (never done after install).

**Laptop (user's ThinkPad X13 Yoga Gen 1):** battery charge limit set 2026-11-21 by the user with
`echo 75 | sudo tee .../BAT0/charge_control_start_threshold` / `echo 80 | ... charge_control_end_threshold`
(firmware read back 75/75, worked: "Not charging" at 77% on AC). At 14:45 the end threshold read 100 again, so it
does not persist; offer a startup service if the user wants it. Remind the user to keep the charger in for long jobs.

**Other work this chat:** entrepreneurship business-plan deck for MedQuill (11 slides, Faisalabad, teacher
Ma'am Sana Nazeer, presenter Danyal; PKR 2,000 / 5,000 plans, ~PKR 20,000 startup, break-even 15 doctors, ask
PKR 1 lakh): https://claude.ai/artifact/XLTjLEGkhTgqV5iQjVmg2y (download icon -> PPTX / PDF).

### 13.000000 STATE (2026-11-17 18:00 PKT) — V15 install, superseded by 13.0000000 above

**Round 8 is COMPLETE** (all labelled data, 6 epochs over 6 Kaggle runs, §13.00000e). Final model = **V15**
(danyalahmad786/omni-urdu-train v3, plan epoch 6.0). **INSTALLED 2026-11-17 ~19:45 (user: "install this version"):
`models/omni-urdu-ft/` = V15 (`omni-ft`); R6 moved to `models/omni-urdu-ft-round6/` (`omni-ft-round6`).** Checked:
`omni-ft` on own_voice_medical_2 = 4.5% (= V15), `omni-ft-round6` = 8.3%.
User rules for Round 8: no new data (part 2) and no install until all 6 epochs were done -> both are now the user's decision.

Runs: run1 V10, run2 V11, run3 V12 (3.15), run4 V13 (4.17) on danyalahmad69; run5 V14 (5.851) and run6 V15 (6.0) on
the second account danyalahmad786 (Fawad's, per user; token `~/.kaggle_fawad/access_token`, never print it).

Local benchmark (`data_yt/bench_v15.log`, WER %; accuracy = 100 − mean WER of the 4 standard sets):

| Set | R6 (installed) | V12 | V13 | **V15** |
|---|---|---|---|---|
| FLEURS | 32.5 | 31.4 | 29.0 | **28.2** |
| own_voice_medical | 5.8 | **4.1** | 5.8 | 5.8 |
| own_voice_medical_2 | 8.3 | 5.1 | 6.4 | **4.5** |
| UrduSpeech code-switched | 35.1 | 32.5 | 34.2 | **29.9** (English kept 52% vs R6 44%) |
| **Accuracy** | 79.6 | 81.7 | 81.2 | **82.9** |
| YouTube held-out (117 clips) | 14.7 | 11.7 | 11.3 | **10.4** (CER 6.0, English kept 77.9%, RTF 0.50; re-run alone after the 17:56 reboot killed bench_v15.sh: `data_yt/bench_v15_youtube.log`) |

V15 is also faster on CPU (RTF ~0.56–0.65 vs ~0.6–0.77). Kaggle's own tests (V13 -> V14): synthetic 3.5 -> 2.4,
unseen 16.2 -> 15.2, English medical 24.8 -> 23.0, real doctors 19.7 -> 19.2.

**Next steps (ask the user first for each):**
1. DONE (2026-11-17 ~18:30): YouTube held-out V15 = 10.4 (best of all models); full table shown to the user.
   After the reboot, download + labelling were restarted with `./run_dataset.sh` and `./awake.sh` started.
   **2026-11-17 ~19:55: ALL STOPPED (user turning laptop off).** Labelling got 0 labels 18:05-19:50 (Gemini 503
   overload x63, 429 per-minute x12; keys 3, 4 at daily limit till 12:59 on 11-18). User: restart labelling AND
   download tomorrow morning (2026-11-18) with `./run_dataset.sh` (+ `./awake.sh` if the lid will be closed).
   **2026-11-18:** restarted 15:47. Download ENDED by itself 17:07 (+5.6 h): video list used up (18,256 found, 6,849
   downloaded, 10,557 behind the 3 h channel cap, 14 left). Totals: train 577.0 h (519.5 labelled, 415.9 accepted),
   test 23.2 h. User agreed (option 1): no new search / cap change for now; labelling catches up (~57 h).
   Labelling 15:47-17:23: 71 requests, 3 ok (1,528 clips accepted), 61 Gemini 503. More data later = a 4th
   `term_queries_4()` search or a higher DOWNLOAD_HOURS_PER_CHANNEL (user decides).
   **2026-11-18 ~18:50: ALL STOPPED (user: "stop every thing").** Labelling day total 15:47-18:45: 135 requests, 4 ok
   (2,032 clips accepted), 127 Gemini 503, 3 x 429; keys 3, 4 at daily limit till 12:59. awake.sh off, power settings
   reset (lid suspend, balanced). Restart = `./run_dataset.sh` (labelling; download has nothing left) + `./awake.sh`.
   **2026-11-19:** restarted 15:20; download ended 15:26 (last videos 0 clips: queue empty). Labelling 15:21-18:10:
   ~125 requests, 23 ok = 6,501 clips accepted (85 x 503). ALL new clips now sent once ("Only 0 new clips"): only
   set-aside retries left (batches of 100). Train 577.0 h, 544.2 labelled, 430.2 accepted; test 23.2 / 23.1 / 15.0.
   **~18:10 ALL STOPPED (user turning laptop off)**, awake.sh off, power settings reset. Next (user decides): upload
   part 2 data (`./upload_data.sh`) + new round, or a new video search.
   **2026-11-20 ~18:20 NEW SEARCH (user: "download youtube videos that has patient and doctor consultation audios"
   + "as much medicine name and test name and illness name or medical condition name as possible"):**
   `data_yt/start_consult_terms4.sh` (log .out) = `consult_find` (28 `consult_queries()` -> search_consult.tsv,
   two-voice check -> consult_checked.jsonl, NOT added: user reviews the TWO+ list, then
   `medquill/dataset/youtube.py consult_add <ids>`; log consult_find.log) -> `terms` (new `term_queries_4()`: 505 searches,
   DISEASES + SYMPTOMS first time, new brand / PK test wordings, HELD_OUT skipped; adds "terms" videos directly)
   -> `download 1000`. CONSULT_TITLE / MEDICAL_TITLE widened (consultation, OSCE, guftagu, mashwara, therapy...);
   fixed `\\b` typos (`hindi\b` was never excluded, `calls` never matched). Labelling + awake.sh running.
   20:05 update: consult check is slow (~2 min/video, 287 title matches -> ~8 h; first 53 gave 11 TWO+, mostly TV
   talk shows / podcasts). So the chain script was killed (consult_find python left running alone) and
   `data_yt/start_terms4.sh` (log start_terms4.out) now runs `terms` -> `download 1000` in parallel (consult_find
   never writes videos.jsonl, so this is safe). Labelling had 0 new clips left (164,805 / 170,947 labelled).
   Term search 4 added 759 videos (68.8 h). By 2026-11-21 05:50 the download had 47.9 h of new speech
   (clips.jsonl 185,074); Gemini daily quota used up at 22:09. consult_find crashed at 66/287 on a TitaNet ONNX
   error -> count_speakers now skips that segment; resumed with `consult(add=False)` (skips checked videos).
   download() now records 0-clip (music / slideshow) videos in failed.jsonl ("no speech") so they aren't retried.
   Final: term download FINISHED 08:39 (62.6 h new speech); consult_find done (172 new checked, 32 TWO+, mostly
   news / English). User approved 7 -> consult_add + downloaded 10:08-10:30: 3 Urdu psychiatry OSCE role plays
   (Essentials of Psychiatry), Dr Ehsan + Dr Sakina live PTV calls, knee physio session, Dr Hira Waseem
   = 514 clips, 1.57 h. clips.jsonl 189,781; disk 3.9 GB free (92%). Download queue empty again.
2. DONE 2026-11-17 (see top of this section). App tests not re-run yet (app was not running). Was: point
   `omni-ft` in medquill/asr/engine.py at `data_yt/kaggle_v15out/omni-urdu-ft` (see how R6 was installed, §13.0000), keep R6 as
   `omni-ft-round6`, re-run the app tests, update §6 results + docs/PROJECT_DOCUMENTATION.md.
3. Part 2 data: `./upload_data.sh` (medquill/training/kaggle_data.py: new part + labels; share each new dataset with the other account,
   Can view; the script prints the link), then a new round with `./train.sh` only on "start it".

**What is running (2026-11-17 18:00):**
- Labelling `./label.sh` (started 13:46; 11 Gemini keys, 1 request / 65 s; log `data_yt/label_sh.out`). 152,865 labels.
- YouTube download `medquill/dataset/youtube.py download 1000` (started 2026-11-17 ~05:00 from the 3rd term search, 48.8 h
  of speech so far this run).
- `./awake.sh` (lid can be closed). The benchmark `data_yt/bench_v15.sh` (finishing).

**Kaggle accounts / GPU (week resets Saturday 05:00 PKT):** danyalahmad69 1.1 h left; danyalahmad786 ~17 h left.
`./train.sh` (= medquill/training/kaggle_train.py) picks the account with the most GPU, checks sharing, syncs the notebook from
medquill/training/train_omni_kaggle.py, pushes; `./train.sh --check` only reports. Download a run's model:
`OWNER=danyalahmad786 NOTEBOOK=omni-urdu-train OUT_NAME=v15 python data_yt/get_kaggle_output.py v3 omni-urdu-ft/`
with Fawad's credentials in env (see `data_yt/get_v15.sh`). `kernels output` is too slow for the 365 MB model.
Open item: Fawad should share omni-urdu-train back to danyalahmad69 (Can view) before danyalahmad69 pushes again.

### 13.00000 Parallel labelling (2026-11-05, user: "send 2 requests parallel per minute, don't wait for the response")
`./label.sh` (and the background loop `./run_dataset.sh loop`, which now just runs label.sh) starts 1 × `medquill/dataset/youtube.py label --one` every 60 s without waiting (2026-11-06: was 2/min, but Gemini's own 429 says the free tier allows 250,000 input tokens/min (`GenerateContentInputTokensPerModelPerMinute-FreeTier`) and one 700-clip batch is ~165–215k, so the 2nd request each minute was always refused; logged as "minute limit"). Even 1/min hit it (preparing a request takes a variable time, so two sends could be <60 s apart): `_wait_send_slot()` makes parallel runs send ≥65 s apart (`SEND_GAP`, `data_yt/dataset/last_send.txt`, lock `.send.lock`).
`--one` = one request only; under `labels_lock` it skips clips claimed by other running labellers (`data_yt/dataset/claims.jsonl`, `{pid, ids}`; a dead pid's claim lapses) and claims its own batch, so parallel requests never send the same audio. At most 20 requests wait at once (~150 MB RAM each). Same key 2, same daily limit — parallel only sends the day's requests sooner; busy answers still don't count. Answers in label.log are prefixed `[#n, sent HH:MM]`.
Pitfall: label.sh runs `pkill -f "[r]un_dataset.sh loop"` — never start it from a shell whose command line contains that text (it kills the shell, exit 144).

### 13.00000 ROUND 7 = Kaggle Versions 7 + 8, started 2026-11-08 20:01 PKT (user: "start it", 2 runs)
- Data: `data_yt/kaggle_youtube/` rebuilt (hard links, status-ok only): **54,112 train clips 192.9 h + 1,058 test 4.0 h**
  (Round 6: 20,267 / 72.9 h), uploaded as **version 2** of `danyalahmad69/urdu-medical-youtube-speech`.
- `data_yt/start_round7.sh` (log `data_yt/round7_start.log`): upload -> wait for version 2 ready -> push run 1
  (V7, first run that continues from the notebook's own previous output, V6) -> when COMPLETE push run 2 (V8, from V7).
  Notebook unchanged (EPOCHS 6, TIME_LIMIT_HOURS 10.5): ~3.5-4 h/epoch expected -> ~2 epochs per run.
  Version 2 ready 21:15; V7 pushed 21:41 (first try waited forever: kaggle prints an "outdated version" warning
  line before Python output -> `| tail -1`; restart without upload: `SKIP_UPLOAD=1 data_yt/start_round7.sh`).
- **V7 result (run 1, 2 of 6 planned epochs, cut by the time limit): WORSE on every test** (benchmark WER 30.7 -> 33.0,
  real doctors 16.0 -> 17.5, trained terms exact 82 -> 70%); notebook passed V6 forward. Cause: LR schedule planned
  for 6 epochs, stopped at ~74% of peak LR. V8 (same settings) cancelled by the user after ~1 h.
  **V9 pushed 2026-11-09 08:2x with EPOCHS = 2** (LR decays to 0 within the run; ~8.7 h).
  **V9 result (2026-11-10, model in data_yt/kaggle_v9out/, asr_engine name omni-ft-v9): NOT installed.** Old 4 sets
  80.0% vs R6 79.6% (FLEURS 31.1/32.5, own 5.8/5.8, own2 7.1/8.3, UrduSpeech 35.9/35.1). Hand-corrected YouTube
  doctors (117 clips): WER 13.5 vs 14.7 but CER 8.4 vs 7.6, Urdu CER 9.5 vs 7.7; worse on 56 clips, better on 47.
  Cause: it writes more English medical words in Urdu letters (اینڈوتھیلیم, سٹیم انہیلیشین, نیوروبایان) - learnt from
  the old labels before the 13.00000d cleanup. Next runs must use the cleaned labels (rebuild + upload version 3). Plan agreed with the user:
  2 epochs per run, continue next week (quota resets 14 Nov) with 2 more runs (LR 3e-5 -> 2e-5 -> 1e-5, + new labels).
- First check of V7's log: "YouTube speech: 54112 training clips" (else it got the old version) and that it loaded
  V6's output. Then fetch V8 (`data_yt/get_kaggle_output.py v8 ...`), benchmark on the 4 sets, install if > 79.6%.
- Labelling 2026-11-08: keys rotate, a key at Gemini's daily limit is skipped until its reset
  (`data_yt/dataset/key_limits.json`); label.sh pauses when all 10 are limited and resumes by itself.

### 13.00000e ROUND 8 = all labelled data, 6 epochs over several runs (prepared 2026-11-12, user: "train with all the label data, 1 or 2 epochs per run, total 6")
- Data: `data_yt/kaggle_youtube_v3/` (hard links, status ok, CLEANED labels): 94,246 clips = 91,049 train (323 h)
  + 3,197 test (12 h), 4.3 GB. Upload as version 3 of `danyalahmad69/urdu-medical-youtube-speech` by
  `data_yt/upload_round8.sh` (log `data_yt/round8_upload.log`; started 2026-11-12 16:00, ~600 KB/s -> ~2 h). It does not push a run.
- medquill/training/train_omni_kaggle.py: `TOTAL_EPOCHS = 6` with ONE linear LR plan (3e-5 -> 0 over 6 epochs) across runs
  (`PlannedLRTrainer`); each run does up to `EPOCHS_PER_RUN = 2` (time limit decides; ~6 h/epoch expected ->
  probably 1 per run) and writes `omni-urdu-ft-hf/schedule.json` {epochs_done}; the next run reads it from the
  previous output and continues the plan. 300 warm-up steps per run (fresh optimizer). Runs after the 6th stop with an error.
  `TIME_LIMIT_HOURS = 9.5` for run 1 (10.38 GPU h left until the 14 Nov reset); 10.5 is fine for later runs.
- Starts from the notebook's latest output = V9 (Round 7). Benchmark after every run vs R6 (79.6%) and the YouTube held-out set.
- Run only on the user's "start it": `.venv-linux/bin/kaggle kernels push -p data_yt/kaggle_round5_kernel` after the upload says ready.
- **User said "start it" 2026-11-12 16:01** (run 1 only): `data_yt/start_round8.sh` (log `data_yt/round8_start.log`)
  waits for the upload + dataset version >= 3 ready, then pushes run 1 (notebook Version 10). First check of its log:
  "YouTube speech: 91049 training clips", "Starting from ...notebooka64f9ecece...", "LR plan: 0.00 of 6 epochs done".
  Runs 2-6 need a new "start it" each (or the user's OK for a chain).
- **Run 1 = Kaggle V10, DONE 2026-11-13 ~04:00** (log `data_yt/kaggle_v10.txt`): 101,818 training clips (91,049 YouTube).
  **Setup took 3.3 h** (filter_readable decoded all 93k YouTube clips) -> only **0.85 epoch** before the 9.5 h limit
  (~6.2 h/epoch). Kaggle tests vs V9: benchmark WER 30.1 -> 34.9, synthetic terms 3.3 -> 6.6, unseen terms 16.2 -> 17.5,
  English medical 23.7 -> 27.7, real doctors (Gemini labels, held out) 23.1 -> 22.4. The "not better" rule then copied
  V9 back into omni-urdu-ft-hf, so **run 1's training is lost for the chain** (only its int8 exists, data_yt/kaggle_v10out/).
- Fixes for run 2 (2026-11-13): YouTube training clips are no longer decoded up front (CTCCollator turns a broken clip
  into 1 s silence with no label); inside the plan the trained model is ALWAYS passed on (no revert; final install
  decision by the local benchmark); runs stop mid-epoch at TIME_LIMIT_HOURS = 10.5 (~1.5 epochs/run, no checkpoints,
  no best-epoch pick; plan continues from the exact fraction); schedule.json has kept/model_epochs and run 1's
  {"kept": false} is read as 0 epochs done. So: ~4 runs x ~10.7 GPU h for the 6 epochs.
- V10 local benchmark (data_yt/bench_v10.log), WER R6 / V9 / V10: FLEURS 32.5/31.1/34.1, own 5.8/5.8/6.4,
  own2 8.3/7.1/6.4, UrduSpeech 35.1/35.9/39.6 -> accuracy 79.6 / 80.0 / 78.4%. **YouTube hand-corrected (117):
  WER 14.7/13.5/13.7, CER 7.6/8.4/6.5, Urdu CER 7.7/9.5/6.7, English kept 66.1/67.0/71.2** -> the cleaned labels fix
  V9's English-in-Urdu-letters problem (best CER of all) after only 0.85 epoch; general Urdu dips (high LR mid-plan). Not installed.
- **Run 2 = Kaggle V11, pushed 2026-11-14 15:04 PKT (user: "start labelling and training")**, from V9 (plan epoch 0),
  same data (version 3), TIME_LIMIT 10.5 -> expect ~1.5 epochs, done ~01:45 on 15 Nov. GPU quota then ~19 h left until 21 Nov.
  Still QUEUED (no free T4) at 17:45; user chose to stay on T4 and let it start by itself (P100 may not support the
  current PyTorch). Labelling + awake.sh stopped 2026-11-14 ~17:40 (122,701 labels). Cancel only via the website
  (the API needs a session id Kaggle does not give for a queued run; V10's was 368807462).
- **Run 2 = V11 DONE (finished by 2026-11-15 09:36)**, log data_yt/kaggle_v11.txt: setup 0.79 h (fix worked),
  epoch 373 min, stopped at **plan epoch 1.61** (10.5 h), model KEPT for run 3 (schedule.json epochs_done 1.61).
  Kaggle tests V9 -> V11: benchmark WER 30.1 -> 33.5, synthetic terms 3.3 -> 5.2 (exact 83 -> 75%), unseen terms
  16.2 -> 18.7, English medical 23.7 -> 26.0, real doctors held-out 23.1 -> 21.5. GPU left until 21 Nov: 19.4 h.
  Local benchmark (data_yt/bench_v11.log), WER R6 / V10 / V11: FLEURS 32.5/34.1/**29.5**, own 5.8/6.4/5.8,
  own2 8.3/6.4/7.1, UrduSpeech 35.1/39.6/35.8 -> **accuracy 79.6 / 78.4 / 80.4% (best so far, V9 80.0)**.
  YouTube hand-corrected (117): WER 14.7/13.7/**12.8**, CER 7.6/6.5/6.4, Urdu CER 7.7/6.7/7.0, English kept
  66.1/71.2/**73.8**. Not installed: user 2026-11-15 "wait until all 6 epochs are done" (R6 stays).
- **Run 3 = V12 pushed 2026-11-15 ~10:00 PKT (user "start it"), RUNNING**, same data as runs 1-2 (part 1 only),
  from V11 (plan epoch 1.61 -> ~3.2). A part-2 upload (3,465 new clips) was started and stopped by the user:
  **user rule: upload part 2 (./upload_data.sh) only AFTER the 6 epochs are complete** — all 6 epochs use the same
  data. data_yt/kaggle_part2/ may hold a half-built folder (hard links); upload_data.sh reuses it.
  **V12 DONE 2026-11-15 ~20:45** (log data_yt/kaggle_v12.txt): stopped at **plan epoch 3.15**, kept. Kaggle tests
  V11 -> V12: benchmark WER 33.5 -> 29.8, synthetic terms 5.2 -> 3.7 (exact 75 -> 83%), unseen terms 18.7 -> 17.3,
  English medical 26.0 -> 24.6, real doctors 21.5 -> 20.4. HF rate-limited the UrduSpeech download (429s) but all
  4000 clips arrived.
- **Run 4 = V13 pushed 2026-11-15 20:51 (user: "stay safe and use remaining hours")** with TIME_LIMIT_HOURS = 7.5
  (only 8.74 GPU h left; **set it back to 10.5 after the 21 Nov reset**). **DONE 2026-11-16 ~04:30** at **plan epoch
  4.17**, kept. Kaggle tests V12 -> V13: benchmark 29.8 -> 28.5, synthetic 3.7 -> 3.5, unseen 17.3 -> 16.2,
  English medical 24.6 -> 25.0, real doctors 20.4 -> 19.7. GPU left until 21 Nov: 1.12 h.
  Local benchmark (data_yt/bench_v13.log), WER R6 / V11 / V12 / V13: FLEURS 32.5/29.5/31.4/**29.0**,
  own 5.8/5.8/**4.1**/5.8, own2 8.3/7.1/**5.1**/6.4, UrduSpeech 35.1/35.8/**32.5**/34.2 -> **accuracy
  79.6 / 80.4 / 81.7 / 81.2%**. YouTube hand-corrected (117): WER 14.7/12.8/11.7/**11.3**, CER 7.6/6.4/6.4/**6.1**,
  English kept 66.1/73.8/73.7/**76.0**. Not installed (wait for epoch 6). Left: 1.83 epochs (~11.4 h) = one 10.5 h
  run (to ~5.6) + a short last run, after 21 Nov, each only on "start it".
- Labelling 2026-11-15: set-aside clips (blocked.jsonl, 21,337) are now retried in batches of 100 -> 25 -> 5 -> 1
  (old table skipped batches of odd sizes like 515); with < 100 new clips waiting, requests take set-aside clips
  instead; GEMINI_API_KEY_11 added 2026-11-16.
- **Second Kaggle account (2026-11-16): danyalahmad786** (Fawad's, per user; he agreed) for 30 more GPU h/week.
  Token in ~/.kaggle_fawad/access_token (outside the repo; use KAGGLE_CONFIG_DIR + KAGGLE_API_TOKEN). The user shared
  urdu-medical-youtube-speech, omni-urdu-ft-current and notebooka64f9ecece with it (Can view). Notebook folder
  data_yt/kaggle_fawad_kernel -> danyalahmad786/omni-urdu-train. find_previous_model() now picks the attached model
  with the most plan epochs (NOTEBOOK_SLUGS), so the plan continues across accounts. danyalahmad69's metadata also
  lists danyalahmad786/omni-urdu-train: Fawad must share that notebook back before danyalahmad69 pushes again.
- **Run 5 = danyalahmad786/omni-urdu-train v1, pushed 2026-11-16 16:03 PKT (user "start it")**, 10.5 h limit,
  from V13 (4.17) -> ~5.6. Expected finish ~03:00 17 Nov. Then a short run 6 (~3 h) on the same account to epoch 6.

### 13.00000f Data on Kaggle in parts: no more full re-uploads (2026-11-12, user: "is it compulsory to upload all data every time?")
Kaggle cannot add files to a dataset version, so: **part 1** = `urdu-medical-youtube-speech` version 3
(`data_yt/kaggle_youtube_v3`, 94,246 clips); later **parts** `urdu-medical-youtube-speech-p2`, `-p3` ... hold only
clips no earlier part has (`data_yt/kaggle_part<N>/`, hard links); **labels** `urdu-medical-youtube-labels`
(`labels_latest.jsonl` = newest text + status of every uploaded clip, ~35 MB) overrides the parts' labels, so a
label cleanup is a small upload. `./upload_data.sh` (= `medquill/training/kaggle_data.py`; `--dry-run`) does both (new part only
if >= 500 new ok clips), waits until ready and adds new datasets to kernel-metadata.json. Parts list:
`data_yt/kaggle_parts.json`; labels hash `data_yt/kaggle_labels.sha256` (set = part 1's labels, so nothing sent yet).
medquill/training/train_omni_kaggle.py `load_youtube_speech` reads every attached folder with clips.jsonl + clips/ and
labels_latest.jsonl (tested with a fake 2-part layout; one part = same result as before). Runs with unchanged data need no upload.

### 13.00000d Label cleanup: English words in Urdu script (2026-11-09, user: "very big problem, we need to solve this")
Hand-correcting the test clips showed Gemini writes many English words in Urdu letters (سائڈ افیکٹس, ریویو, ڈلیوری,
فارما) and drops the madd as a lone ا ("خون بھی ا سکتا ہے"), so the training labels have the same noise.
- Pre-corrected all 396 unsaved test drafts (234 changed, 513 fixes; Gemini's text kept as drafts.gemini.jsonl).
- Checked every Urdu-script word occurring 9+ times in the labels (~6,600 words): 1,675 new English words in
  `vocab/urdu_script_english.txt` (loaded by english_spellings()); ~70 two-sided words (مین, نیم, ملک, ریڈ, فیس)
  changed only next to an English word (_NEXT_EN / _PREV_EN in medquill/dataset/youtube.py); phrases: first aid, test kit,
  contraindication, intramuscular, centimeter, ml, milligram. Lone ا before رہ/جا/سک/گئ/کے/کر -> آ (standard_urdu).
- Effect (dry run): 25,969 of 76,866 labels changed, ~43,000 words (1.5% of all label words).
- 130 Sindhi/Pashto labels (8 videos) now get status "other language (Sindhi / Pashto)" and are not trained on.
- to_english() now looks single words up in a dict (was one 3,000-way regex: 13 ms per label).
- `data_yt/renormalize_after.sh` applied it to labels.jsonl, and again after the labellers started before the change.
- Words seen fewer than 9 times are not checked yet (tok11-15 in the scratchpad were left); Round 7 (V9) trained on the
  old labels, so next week's runs are the first with clean labels.

### 13.00000c Bigger hand-corrected test sets (2026-11-09, user: "test on bigger data")
- Old 4 sets are ~30 clips each (1-2% WER differences = noise). Held-out YouTube test split had only 3 channels and
  26 clips with a brand/test name -> **12 medicine / lab-test channels from the second terms search moved to test**
  (`TEST_CHANNELS_TERMS` in medquill/dataset/youtube.py; 193 videos, 2,129 clips, 8.1 h; none in Round 7 data, none labelled).
  They are labelled first (`_label_groups` sort), then the other terms/consult clips.
- `./correct.sh` (= `medquill/dataset/correct_test_set.py prepare` + `serve`, http://localhost:8771): listen, fix Gemini's draft, save
  -> `eval_sets/youtube_heldout/` (300: <=150 from the 3 old test channels + new channels) and `eval_sets/youtube_terms/`
  (150 clips with a brand/test name). Only saved clips get a .txt, so medquill/evaluation/benchmark.py scores hand-corrected text only.
  Git-ignored (YouTube audio). Re-run prepare (correct.sh does) after labelling to fill the sets.
- Kaggle `YOUTUBE_TEST = 2000` (all held-out clips, was 300) from the next run on (V9 still has 300).

### 13.00000b Second medicine / lab-test search (2026-11-08 21:54, user)
- Download had finished (8 videos left; all 1,191 term videos done). `term_queries_2()` = second wording per brand/test
  ("<brand> ke fayde aur nuksan", "<test> test kya hai urdu" + 10 generic); `find_term_videos` searches both lists
  (607 new queries incl. ~230 first-wording ones never searched) and now counts a channel's earlier term videos
  toward its 2 h. `data_yt/start_terms2.sh` = terms -> download 1000 (logs terms.log, download.log).
- Labelling order (user 2026-11-08): clips of terms/consult videos first (`_label_groups` stable sort), then the
  rest in clips.jsonl order. At the change: 24,868 such clips (88.1 h) of 49,338 (174 h) waiting.

### 13.0000 ROUND 6 = Kaggle Version 6, DONE 2026-11-02 ~04:00 PKT (user: "train it on 6 epochs") — installed as omni-ft
- 31,036 training clips, started from omni-urdu-ft-current (round 5). **99 min/epoch → TimeLimit stopped after epoch 5**
  (run 599 min). Kaggle log R5 → R6 WER: hand-corrected 33.5 → 30.7; trained synthetic terms 8.4 → 3.5 (exact 61 → 82%);
  unseen terms 18.7 → 18.3 (18 → 21%); real English medical 22.4 → 23.6 (worse); **real doctors held-out 17.5 → 13.9**.
  Local 4 sets: see §6 (79.6% vs 78.9%).
- **Not saved to omni-urdu-ft-current: "no KAGGLE_API_TOKEN secret"** — and HF_TOKEN also never reaches runs: secrets
  are not attached to versions pushed with `kaggle kernels push`. So omni-urdu-ft-current is still ROUND 5. Fix needed
  before round 7 → **DONE 2026-11-02 (user: "version 7 must train on version 6, saved on Kaggle")**: kernel-metadata
  `kernel_sources: ["danyalahmad69/notebooka64f9ecece"]` (the notebook's own previous version's output);
  `find_previous_model()` prefers a path containing `NOTEBOOK_SLUG`, else omni-urdu-ft-current (round 5) as fallback;
  `main()` stops at once if the own output is not attached (set `NOTEBOOK_SLUG = ''` to allow). If a run is not better
  (same rule as before), it copies the model it started from into its `omni-urdu-ft-hf` output, so the chain always
  holds the best model; its int8 is still the new model, for comparison. `publish_model`/KAGGLE_API_TOKEN removed.
  Untested: whether Kaggle accepts a notebook as its own input — check the first lines of the v7 log.
- Output downloader now in the project: `data_yt/get_kaggle_output.py v6 omni-urdu-ft/` (→ data_yt/kaggle_v6out/).
- GPU quota is **30 h/week** (`kaggle quota`), not 6 h. Round 5 used 3.45 h (setup 66 min, ~65 min/epoch for 24k clips).
- Data: new fixed private dataset **`danyalahmad69/urdu-medical-youtube-speech`** (`data_yt/kaggle_youtube/`, hard links,
  status-ok only: 20,267 train clips 72.9 h + 605 test 2.3 h, 982 MB). Future rounds: rebuild that folder and upload a
  new **version** of the same dataset (`kaggle datasets version -p data_yt/kaggle_youtube -m ... --dir-mode zip`).
- Settings: `EPOCHS = 6`, `TIME_LIMIT_HOURS = 10.5` (`TimeLimit` callback: no epoch starts that would end after 10.5 h;
  best saved epoch is used). Expected ~31k clips → ~84 min/epoch → ~9.5 h. Starts from `omni-urdu-ft-current`
  (round 5); saves back there if better (KAGGLE_API_TOKEN secret).
- Notebook folder `data_yt/kaggle_round5_kernel/` (now `train.ipynb`); `data_yt/start_round6.sh` = upload → wait →
  push → restart download; log `data_yt/round6_start.log`. Its wait loop never matched (`datasets files` is paged; use `kaggle datasets status <id>` = ready) → pushed by hand.
- When done: fetch v6 int8 (scratchpad get_r5.py with "v6"), benchmark vs omni-ft (round 5) on the 4 sets, install if
  better (round 5 → `models/omni-urdu-ft-round5/`), report accuracy = 100 − mean WER.

### 13.000 ROUND 5 DONE (2026-10-31 21:59 PKT) + "current model" dataset (user: no more model re-uploads)
- Kaggle log (round 4 → round 5, WER): real doctors held-out YouTube 26.2 → **17.6%**; synthetic trained terms
  17.4 → 8.4% (terms exact 48 → 61%); 48 unseen terms 25.4 → 18.8%; real English medical 23.7 → 22.5%;
  30 hand-corrected UrduSpeech 33.9 → 33.5% (CER 17.3 → 17.7); int8 on those 30: WER 33.6%.
- Output being fetched to `data_yt/kaggle_r5out/` (`get_r5.py` in the session scratchpad = get_r4 with v5); YouTube
  download paused for bandwidth meanwhile (restart: `./progress.sh`). Then: install as `models/omni-urdu-ft-round5`,
  benchmark vs `omni-ft` (round 4) on the 4 eval_sets/ sets (engine names `omni-ft-round4/5` added in medquill/asr/engine.py),
  install as `omni-ft` if better (round 4 → `models/omni-urdu-ft-round4/`), update both docs.
- **2026-11-01: int8 fetched, benchmarked, installed (see §6).** **`omni-urdu-ft-current` created 2026-11-01 13:34 PKT (private, round 5 full model, 1,302,036,744-byte safetensors).** User added the KAGGLE_API_TOKEN secret to notebooka64f9ecece on 2026-11-01 (unverified until the next run log shows "Saving the model to ...").
- **22:40 user shut the laptop down mid-download** (int8 147 of ~365 MB, safetensors not started; the upload of
  `omni-urdu-ft-current` had NOT happened). Resume: recreate get_r5.py (= get_r4.py with OUT kaggle_r5out, "v5",
  prefixes `omni-urdu-ft-hf/` + `omni-urdu-ft/`, SIZES {}), run it (curl -C resumes), then
  `kaggle datasets create -p data_yt/kaggle_r5out/omni-urdu-ft-hf` (metadata already there; private by default).
- **2026-11-01 13:30: batch size 250 → 500** (user asked to test). One 500-clip request: 677 s, all numbers 1..500,
  497/500 accepted, 154k prompt tokens (151k audio), **41.6k output tokens** (output limit probably ~65k → 750+ risky).
  Default now `label(batch=500)`; `label --batch N` overrides; blocked 500-batches retry as 25 (`sizes`); urlopen
  timeout 2400 s; successful batches log usage. Same 20 requests/day → ~2× hours labelled per day.
- **14:08 test of 700 clips (1.89 h speech): 900 s, numbers OK, 666/700 accepted (end of batch not worse), 58.3k of
  65,536 output tokens.** 1000 impossible (≈83k). Answer tokens ≈ 0.27 × audio tokens, so batches are now capped by
  speech: `label(batch=700)` + `MAX_BATCH_HOURS = 1.8` (≈ 55k tokens) → with today's ~13 s clips ≈ 500 clips/1.8 h
  per request (was 1.3 h at 500 short clips).
- **User rule (2026-10-31): "we just give a dataset and it trains on the current model".** New: private dataset
  **`danyalahmad69/omni-urdu-ft-current`** = the current full model. `medquill/training/train_omni_kaggle.py` → `publish_model()` saves
  each run's model as a new version of it **only if better** (hand-corrected benchmark WER not worse by > 0.01 and
  real-doctor YouTube WER not worse), using Kaggle secret **`KAGGLE_API_TOKEN`** (user must add it once in the
  notebook: Add-ons → Secrets; token from kaggle.com/settings → API). Kernel metadata now attaches `-current`
  instead of `omni-urdu-ft-round4-hf`. First version (round 5) is uploaded once from the laptop.

### 13.00 ROUND 5 TRAINING (pushed 2026-10-31 18:31 PKT) — finished, see 13.000
- Kaggle notebook `danyalahmad69/notebooka64f9ecece` **Version 5** = Round 5 (status RUNNING at 18:32). Est. ~4.5 h of
  the GPU week (was believed to be 6 h; `kaggle quota` 2026-11-01 shows **30 h/week**, 3.45 h used by round 5) (0 used before; quota resets 2026-11-07). Cancel only on the website.
- Inputs (all PRIVATE, user rule: dataset never public): `paultimothymooney/medical-speech-transcription-and-intent`,
  **`danyalahmad69/urdu-medical-youtube-speech-r5`** (13,180 train clips 47.8 h + 606 test-channel clips 2.3 h, status-ok
  labels only; built with hard links in `data_yt/kaggle_round5/`), **`danyalahmad69/omni-urdu-ft-round4-hf`** (Version 3's
  full model re-uploaded, because the latest notebook version 4 has no output → `find_previous_model` continues from it).
  Notebook folder: `data_yt/kaggle_round5_kernel/` (kernel_sources empty).
- Settings (commit `caf6cdd`, pushed with medquill/dataset/medical_sentences.py: 264 brands/104 tests): TRAIN_CLIPS 4000, SYNTH 5000+1500,
  EPOCHS 2, LR 3e-5, YouTube all hours, YOUTUBE_TEST 300.
- When done: fetch Version 5 output (`version_label` for v5; signed URLs + curl resume, §9) → install int8 as
  `models/omni-urdu-ft/` (move round 4 to `models/omni-urdu-ft-round4/` first) → benchmark the 4 test sets vs §6 + the
  YouTube held-out doctors (Kaggle log) → update both docs. If it ran out of quota, check the log for the epoch reached.

### 13.0 CURRENT STATE (2026-10-28 14:10 PKT) — read first
- **Running:** download (`run_dataset.sh` → `medquill/dataset/youtube.py download 1000`, detached) and labelling in the
  user's terminal via `./label.sh` (foreground loop: `label`, then 2 min, until "daily limit"). The background label
  loop (`run_dataset.sh loop`) is stopped while label.sh runs; `./progress.sh` starts it again (it also starts the
  download if needed). After a laptop restart: user runs `./progress.sh`.
- **Labelling problem of 26–28 Oct:** Gemini 3.8 Flash overloaded (503 / no answer) most of the time, and one batch
  was refused by Google's content filter (`blockReason: OTHER`) — that batch was hit first on every try ("mismatch at
  clip 0"). Fixed: refused batches → `blocked.jsonl`, retry later with `label --blocked` (25 → 5 → 1); one try per run
  (`retries=1`), retry every 2 min (user's wish) with `MAX_FAILED_PER_DAY` = 10, no requests after "daily limit"
  until 12:00 PKT; `gemini_attempts.tsv` logs every request; `_post` keeps `last_finish`. **2026-10-28 14:30 hardening (user: refused batches must never
  be re-sent or trained on):** `REFUSED` regex also catches empty answers with finish reason SAFETY/PROHIBITED_CONTENT/
  BLOCKLIST/SPII/RECITATION/OTHER (not only `blockReason`); a batch whose answers mismatch is logged in
  `dataset/mismatched.jsonl` (first clip id) and on its 2nd mismatch goes to blocked.jsonl too. Tested with a fake
  Gemini. Blocked clips have no label → `train_omni_kaggle.load_youtube_speech` (status "ok" only) never uses them. Free tier: 20 requests/day
  per model, failed ones count. If 3.8 Flash stays overloaded for days: test older free models (3.7/3.6 Flash, each
  has its own 20/day) on the 30 hand-checked clips (`medquill/evaluation/benchmark.py`) before using one — user has not decided.
- **RULE (user, 2026-10-28/31): ONE rule only — a request to Gemini every 30 s, always** (1 min on 10-31 morning, 30 s from 10-31 15:30). No local "daily limit"
  guess, no busy pause, no 30-min wait (`BUSY_PAUSE_MIN`/`MAX_FAILED_PER_DAY` and the pre-send checks were removed);
  `label.sh` no longer stops at "daily limit"; every run prints Gemini's own answer. `run_dataset.sh loop` and
  `label.sh` sleep 30 s. (Older text below about 2 min / 30 min / 10 failed tries is outdated.)
- **Keys:** `.env` now has only `GEMINI_API_KEY_2` (+ Deepgram). Key 1 was removed by the user; the user dropped the
  "tests on key 1" rule. The user's screenshots showed the keys twice → recommended creating new keys (not done yet).
- **14:12 PKT: review backlog cleared.** All 141 undecided review candidates decided by Claude (read the text,
  `"by": "claude (read the text)"`): 62 agree-disagreement + 38 length rejects → mismatch; 41 promo/repeated → 16 ok,
  14 irrelevant, 11 promotion (§13.6a standard). 0 candidates left. Today's quota: 10 tries since 12:00, 1 ok.
- **Next steps:** (1) watch labelling; when quota allows run `label --blocked`; after each labelling day decide the
  new review candidates the same way; (2) after the download: `voices` + `speakers`, speaker review page, dataset statistics for the paper;
  (3) Round 5 data: edge-tts set with new terms; push `medquill/dataset/medical_sentences.py` (ask); Kaggle upload (ask); train
  only on "start it".

### 13.1 Why and how
Rounds 3→4 showed synthetic speech gives shrinking gains; the model needs **real Pakistani voices** about
health. Pipeline (`medquill/dataset/youtube.py`, steps run as `python -m medquill.dataset.youtube <step>`):
`search` (≈190 YouTube queries → `data_yt/search.tsv`) → `sample` (2-min sample per channel, transcribed by
omni-ft: ≥120 words/min, ≤60% English) → `collect` (channel video lists → `dataset/videos.jsonl`) →
`consult` (doctor–patient videos, §13.4) → `download` (audio → Silero VAD clips 2–20 s, Ogg Opus 16 kHz mono,
~12 MB per hour of speech → `dataset/clips/<video>/<video>_NNNN.ogg`, `dataset/clips.jsonl`) → `label`
(Gemini → `dataset/labels.jsonl`) → `stats` / `view` (`dataset/index.html`: totals, per-channel table, every
clip with audio player + RTL transcript, filters by channel/status/text). Every step resumes where it stopped.

### 13.2 Where things are
- Data on the user's second partition **"Storage"** (28 GB ext4, auto-mounted at
  `/mnt/b98a223e-08d8-43f3-847e-6e2f2cfa36ad`) in `urdu_asr_data/youtube/`; the project's **`data_yt` is a
  symlink** to it (git-ignored as `data_yt`). Main disk has only ~9 GB free — keep data on Storage.
- **Start/stop everything:** `./run_dataset.sh` (download + labelling loop, fully detached with `setsid nohup`),
  `./run_dataset.sh stop`. Logs: `data_yt/download.log`, `data_yt/label.log` (grep-buffered: lines appear when a
  run ends), `data_yt/consult.log`. Progress: `.venv-linux/bin/python -m medquill.dataset.youtube stats`.
  Viewer: `python -m medquill.dataset.youtube view && firefox data_yt/dataset/index.html` (Ctrl+Shift+R to reload).
- **Jobs MUST be started detached** (`setsid nohup … < /dev/null &`): a Claude session restart killed plain
  nohup'd children on 2026-10-26 (~5 h lost). Never `pkill -f` a pattern that appears in your own command
  line (it killed my shell); use `pkill -f "[y]outube_dataset.py download"` style or `./run_dataset.sh stop`.

### 13.3 Channels and splits
- ~1,000 candidate channels searched → **122 channels accepted**, then **8 Indian channels excluded**
  (`EXCLUDE`, `EXCLUDE_PREFIX`, `excluded()`; Apollo 24x7, Fortis, Dr Himanshu Tyagi, Dr Amod Manocha,
  Dr Nitesh Raj, Dr Piyush Ranjan, RajNEET, Healthy Hamesha) plus homeopathy/religious/English-only ones;
  `NOT_DOCTOR` regex for herbal/hakeem/news/cooking names. Pakistani non-medical channels kept (still Urdu).
- **Download cap `DOWNLOAD_HOURS_PER_CHANNEL = 3`** (≈114 channels × 3 h ≈ 340 h; more voices beat more hours
  of one voice); the rest stays listed in videos.jsonl (14,832 videos ≈ 1,200 h) for later.
- **Test = whole held-out channels** `TEST_CHANNELS`: NephChat (Dr Shafiq Cheema), Dr Asif Izhar, Dr Saima
  Zaki, 2 h each; `TEST_DOCTORS` regex keeps their guest appearances on other channels out of training.

### 13.4 Doctor–patient consultations (Fawad's goal, 2026-10-26)
Two-person consultation audio is what the app hears → **no hour cap, downloaded first** (`"consult": true`
in videos.jsonl/clips.jsonl). Found per video: `CONSULT_TITLE` (live OPD, consultation, patient/clinical
interview, session, live caller, Q&A…) + `MEDICAL_TITLE` for title-only hits, minus `NOT_CONSULT`
(mukalma/cartoon/comedy/news/app ads/Hindi), then `count_speakers()` = TitaNet voiceprints of VAD segments,
greedy clustering (cos ≥ 0.5), voice counts if ≥ 15% of speech (tested: 1 doctor → 1, two mixed → 2) on a
3-min sample; results in `dataset/consult_checked.jsonl` (94 checked). **11 kept after manual review (~4.3 h):**
Dr Sabahat Khan live consultation, Dr Raheel Shehzad Rathore live caller program (98 min), Care & Cure Urdu
therapy session demo, SAMAA "Live Caller" health episodes (Dr Batool Ashraf, Dr Safia, bipolar, Dr Kiran Javed),
Al-Shifa Eye Care live Q&A ×2, HTV Health Show, KKT Dr Neelam Rahat Q&A. Dropped: news, vlogs, family/religious
caller stories, English/Indian role-plays, Pashto, homeopathy, re-uploads (Subh Ka Samaa channel).
Dr Bilquis "Live OPD" = her alone answering comments (1 voice). **Real consultations are rare on YouTube** →
recommended: team role-play consultations recorded with the app (two people, pause after each line), hand-
corrected → strongest test set; maybe hold out one consultation source as a real-consultation test.

### 13.5 Labelling with Gemini
- Teacher comparison on the 30 hand-corrected UrduSpeech code-switched clips (`medquill/evaluation/benchmark.py`):
  **gemini-3.8-flash WER 17.1% / CER 12.0% / English kept 83.2%** (17.4% after our cleanup) vs omni-ft 35.8/21.0/57.1.
  Rejected: gemini-3.5-transcribe (ignores prompt, English in Urdu script, 25 req/day), Whisper large-v3-turbo
  (WER 144%, loops), Deepgram Nova-3 ur 45.3% (0% English kept) / multi 80.3% (Devanagari) / medical-en 79.4%,
  Gemma 4 E4B 41.9% / E2B 71.0% / 12B-4bit 73.2% (Kaggle notebook `danyalahmad69/gemma-urdu-asr-test`),
  VoiceStudio (just a Whisper front-end), YouTube auto-captions (Urdu treated as Hindi, Devanagari).
  Gemini Pro models: free quota 0. Claude cannot hear audio.
- **2026-11-30 retest (3.8 Flash 503 "high demand" since 11-21):** free-key probe: 3.5/3.6/3.7/3.8-flash + flash-latest = 503; omni-1.1/1.2-flash + gemini-4-* = free quota 0; 2.5-flash gone. Answering: gemini-3.5-flash-lite WER 54.4% (18/30 clips Roman Urdu), gemini-3.1-flash-lite WER 66.3% (27/30 Roman Urdu) on the same 30 clips -> **rejected, stay on 3.8 Flash** and wait out the overload. Note: `GEMINI_API_KEY` (no number) now returns 403; benchmark with `GEMINI_API_KEY=<key_1> python -m medquill.evaluation.benchmark ...`.
- **2026-11-30 gemini-3-flash-preview** (user: "test gemini-3-flash-preview"; others report it answers on free tier): same 30 clips **WER 13.0% / CER 11.5% / Urdu CER 14.7% / English kept 91.3%** (3.8 Flash: 17.1 / 12.0 / – / 83.2). 3 clips with no Urdu script are 2–3-word mostly-English clips ("Good morning Pakistan") = fine. Slow: benchmark took >10 min (RTF 3.65; GeminiASR waited out busy answers). Not switched: labelling stays on 3.8 Flash unless the user says so.
- **SWITCHED 2026-11-30 ~16:30 PKT** (user: "switch to gemini-3-flash-preview and save it on a separate place so that i recheck it before training"): `youtube_dataset.LABEL_MODEL = "gemini-3-flash-preview"`; its labels go to **`data_yt/dataset/labels_preview.jsonl`** (same row format, `model` field set), NOT labels.jsonl. Nothing that trains or uploads (medquill/training/kaggle_data.py, medquill/training/train_omni_kaggle.py, medquill/dataset/correct_test_set.py) reads it; `normalize_if_free()` is skipped for it. Clips in either file count as labelled. **Before training: the user rechecks the preview labels, then they are merged into labels.jsonl + normalize_labels()** (merge step not written yet). Back to 3.8 Flash: set LABEL_MODEL = "gemini-3.8-flash".
  First preview requests (~500-clip batches): 5 of 6 cut off (finish MAX_TOKENS: ~30k thinking + ~35k label tokens > 65k output cap). Fix: `label()` batch default 250 for non-3.8 models (700 for 3.8); thinking left as benchmarked. The 5 cut-off batches were removed from mismatched.jsonl (backup in the session scratchpad) so they are not blocked. First good batch: 514 clips, 1.80 h, all Urdu script, 14.7 letters/s (3.8: 15.2); 9.5% of words in English letters vs 13.4% in recent 3.8 labels (different channels; check in the recheck). `status` is only check_label(): ad / intro detection runs in normalize_labels() after the merge.
  **Recheck page (2026-11-30): `./review_preview.sh` -> http://localhost:8772** (`medquill/dataset/review_preview.py`). Shows the preview labels in a fixed shuffled order (md5 of id). Redesigned same day for keyboard only (user: "less clicks, submit without the mouse"): one clip at a time, plays by itself; Enter = correct -> next, E (or Tab) = fix, type, Enter saves (unchanged text = correct), Esc cancels, R = reject, Space play/pause, Left replay, Up/Backspace = back to the previous clip to change it. Decisions appended to **`data_yt/dataset/preview_review.jsonl`** {id, decision ok|fixed|reject|undo, text} (last row per clip wins); labels_preview.jsonl is never changed. Page shows label word error (from fixes) and rejected share. Merge into labels.jsonl not written yet: build when the user says the check is done (fixed text must survive normalize_labels(), which works from `raw`).
  **English-word pass on preview labels (2026-11-30, user: "update the urdu words in english"):** all 2,150 Urdu-script word types in 5,170 preview labels seen <25x in labels.jsonl were read; 255 English words (مینیئرز=meniere's, کرونری=coronary, البینڈازول=albendazole ...) appended to vocab/urdu_script_english.txt; labels_preview.jsonl re-run through to_english(raw): 263 labels changed (~400 words); before/after page data_yt/updated_preview_labels.html (backup of the old file in the session scratchpad). Channel "صحتك فى خمسة" (Egyptian Arabic, 21 preview clips, 0 in labels.jsonl) added to EXCLUDE (user: "yes exclude"); review page skips excluded channels; the merge must skip them too. Review page now shows words to_english() changed from Urdu script in green (2,457 of 5,899 clips have some).
- Code: `asr_engine.GeminiASR` (`api_key()` reads `.env`; `_post` waits out 503/per-minute 429, stops on
  "per day"; `transcribe_many` for benchmarks, per-clip cache `results/gemini_cache/`), `asr_engine.DeepgramASR`.
  `youtube_dataset.label()`: **`LABEL_PROMPT`** (every English word in English letters, with right/wrong example),
  **250 clips per request** as audio/ogg parts with numbered answers `{clip, text}` (batch rejected unless numbers
  are exactly 1..N; checked vs omni-ft: no misalignment), ~53 min of speech per request, ~8 min per answer
  (urlopen timeout 1200 s). Free limit **20 requests/day per project**, resets ~midnight Pacific ≈ noon PKT →
  ≈15–17 h of speech/day.
- **Keys** (`.env`, git-ignored): `GEMINI_API_KEY` = Danyal's (backup/benchmarks), `GEMINI_API_KEY_2` = a
  teammate's personal account = **`LABEL_KEY`** (team plans billing there after the free tier),
  `DEEPGRAM_API_KEY` (Fawad's, $200 credit, unused). **Policy: one key does the labelling; never rotate keys or
  use extra accounts/projects to get past the free daily limit** (against Google's terms; declined several
  times 2026-10-25/26, last when the user asked to switch to key 1 after key 2's limit — offered: switch the
  label key permanently from the next day, or enable billing with a spending limit). Paid estimate: tens of USD
  for ~330 h (user to check prices). Free tier → Google may use data → **public YouTube audio only**.

### 13.6 Label cleaning (`normalize_labels()`, runs after every labelling run; `raw` keeps Gemini's text)
1. `to_english()`: Urdu-script spellings of English words → English (term lists of medquill/dataset/medical_sentences.py +
   `EXTRA_ENGLISH`, **3,227 spellings**; 2026-10-26 evening: ALL 8,311 Urdu-script word types of the 4,860 labels
   re-read, ~1,400 added, 1,374 labels changed. After each labelling day scan only NEW word types: words first
   seen in the newest rows of labels.jsonl). Then `ENGLISH_NEIGHBOURS` (ambiguous words fixed only next to a
   telling English word: "warm اپ"→warm up, "sugar لو", "ویٹ gain", "important رول", "plate فارم"; bare اپ is
   usually آپ without madd, so never converted alone) and `_sandwiched()` (`SANDWICHED`: آر/دا/از/اف/ٹو/ون/بی/سو/
   ہیو/اوے/سیڈ… → English only with English words on both sides; اف→if before a pronoun, ٹو→two after stage/type). `NOT_ENGLISH` = also-Urdu words never converted (کف ریش ویٹ لو ڈاکٹر نرس
   ہسپتال بیٹا گرے پنڈ از کار ویک ایٹ فٹ اپ پن رول فارم سیلز آف; also avoid ساس، لیس، نیو، بیک، آل، پول، کٹ، گرو،
   پری، باس، کال، سیل، مس، سو). ڈاکٹر/نرس/ہسپتال stay Urdu (as in the synthetic data). Fillers uh/um removed.
   Matching uses Urdu *letters* as word boundaries (Urdu ۔ ، ؟ do not block a match).
2. `REPEATED`: ≥50% of a clip's 4-word phrases occur in 3+ videos (channel ads like oladoc's "Fit" plug,
   recurring intros/outros).
3. `PROMO_STATUS` via regex `PROMO`: subscribe/like/share, contact/WhatsApp/appointment/booking, links/comments,
   self-introductions ("میرا نام ڈاکٹر…"), "آج کی video" / "next video", app/platform plugs, podcast — tuned to keep
   "potassium channel", "tips follow کریں", "خزانے… ملتے ہیں".
4. `check_label()`: empty, not speech, Devanagari, letters/second outside 2–25, repetition loops.
5. **Punjabi clips are KEPT (user decision 2026-10-26: "dont remove punjabi clips").** 16 clips (mostly "Health
   Care Hospital", navel-treatment patients) are Punjabi in Shahmukhi; a Punjabi filter was built and removed.
8. **Spelling standard (user rule 2026-10-26, for the paper): perfect English medical spelling + standard Urdu.**
   `normalize_labels`: text = `standard_urdu(standard_english(to_english(raw)))`. `standard_english`: hyphen→space
   (synthetic writes "x ray"), British→American (`ENGLISH_SPELLING`; synthetic uses anemia/tumor), Gemini typos,
   split compounds joined when the joined word is in /usr/share/dict (anti biotics→antibiotics). English check:
   only 282 word types not in dictionary, nearly all correct medical terms/drugs. `standard_urdu`: Arabic letters
   ي ك ه ة→Urdu, tatweel/ZWNJ removed, Urdu/Arabic digits→0-9 (synthetic: "5 mg"), helper verbs spaced (`JOINED`:
   ہوجاتا→ہو جاتا), `URDU_SPELLING` (missing madd: اپ→آپ 1,629×, اج→آج…; لئے→لیے, کیجئے→کیجیے, چاہئیں→چاہییں).
   Madd-less forms that are other words are NOT changed (اٹھ/آٹھ, او/آؤ, ان/آن, اس, اب, انا, اگ, ام, ال, اڑ, اول).
   1,270 labels changed. After each labelling day also check: new English words vs dictionary, new Urdu variant
   groups (key: آ→ا, ئ→ی). `labels_lock()` (fcntl on data_yt/.labels.lock) serialises label appends and cleanup.
7. **Hand review `python -m medquill.dataset.youtube review`** (user's request 2026-10-26): local page http://localhost:8770
   (stdlib server, 127.0.0.1; started detached via `data_yt/start_review.sh`, log `data_yt/review.log`). Shows only
   UNSURE clips (`review_candidates()`): promo caught only by weak PROMO patterns (not `SURE_PROMO`: subscribe/like/
   share/channel/link/comment/WhatsApp/oladoc…; those stay auto-removed), REPEATED without sure-promo words, length
   rejects, and ok clips with agree CER > `MISMATCH_CER` 0.5. Buttons OK / Promotion / Irrelevant / Text doesn't
   match → appended to `dataset/review.jsonl` (last wins). `normalize_labels()` keeps the filter verdict in
   `auto` and sets `status` = hand decision if any (`DECISIONS`), else auto. 194 candidates at first start.
   "booking" promo pattern narrowed to "booking کریں/کروائیں/کے لیے" (gynae "booking visit" clips were lost).
6. **Agreement check `python -m medquill.dataset.youtube agree`** (added 2026-10-26): omni-ft transcribes every "ok" clip
   on CPU (nice 10, 3 threads, ~4 min per 50 clips ≈ 6 h for 16.5 h; resumes) → `dataset/omni_ft.jsonl`
   `{id, omni, cer}` (CER of omni-ft vs Gemini label after to_english). Started detached 18:20 PKT via
   `data_yt/start_agree.sh`, log `data_yt/agree.log`. 50-clip test: median CER 7%, max 21% (all omni-ft
   misspellings) → Gemini labels accurate. NEXT: when done, read the high-CER clips (e.g. CER > 0.5), decide a
   threshold with the user, add a status for them; run `agree` again after each labelling day.

### 13.6-STATE (2026-10-27 07:15): speakers/agree results (still to act on)
`agree` done 4,482/4,482 (median CER 0.10; 83 > 0.5). 62 disagreement clips still undecided on the review page →
mark "mismatch" per the user's standard (§13.6a). `voices`+`speakers` done for 1,931 videos (447 speakers ≥ 3 min,
gender_auto 239 F / 208 M — suspicious, pitch cut-off 165 Hz may be too low; test speakers' closest train voices
0.63–0.66 → check by ear). Rerun `voices` (resumes) then `speakers` after the download ends. TODO: speaker review
page (gender + role + the 3 test/train voice pairs).

### 13.6c Medicine / lab-test videos + outage fixes (2026-10-27)
- `python -m medquill.dataset.youtube terms` (`find_term_videos`): ~170 searches (`term_queries()`: "<brand> uses in urdu" for
  BRANDS, "<test> test in urdu" for PK_TESTS, + generic) → `data_yt/search_terms.tsv`; keeps 1–30 min videos whose
  title says Urdu/Pakistan or has Urdu script (`URDU_TITLE`), no Devanagari, not excluded/herbal, ≤ 2 h per channel →
  videos.jsonl `"terms": true`; downloaded right after consultations, exempt from the 3 h channel cap. Result:
  **1,191 videos, 92.4 h of video, 430 channels** (pharmacy/medicine-info channels: "Risek Insta Sachet Uses in Urdu").
  Risks: some Indian ("Urdu/Hindi", "IP") and possibly AI-voiceover channels → check after labelling (speaker step).
- YouTube "Sign in to confirm you're not a bot" rate limit hit ~1,191 videos on 2026-10-26 night and they were
  wrongly put in failed.jsonl → removed again. Now `audio_cut` raises `TemporaryError` (`TEMPORARY` regex: bot check,
  DNS, timeouts, 429) and `download` waits 2→4→…→60 min and retries the same video; 3 s pause between videos.
  `search` no longer marks a query done when blocked/offline. failed.jsonl now 22 real failures.
- Plan agreed with the user (zero budget): term lists (brands harvested from these titles + hand-written common
  Pakistani brands/tests, Urdu-script spellings in medquill/dataset/medical_sentences.py), free edge-tts Urdu voices, free voice
  cloning on Colab, listen-and-repeat recordings. Not started yet beyond the search.

### 13.6d medquill/dataset/medical_sentences.py expanded for Round 5 (2026-10-27) — NOT pushed yet (Kaggle reads it from GitHub; ask)
BRANDS 101 → **264** (brand forms harvested from the 1,191 medicine-video titles: "septran ds", "nuberol forte",
"galvus met"…; new brands seen ≥ 2× in titles: zinacef, montika, methycobal, hepa merz, citanew, daflon, myteka…;
plus commonly prescribed Pakistani brands written by Claude: synflex, arcoxia, cefiget, diamicron, janumet, forxiga,
lipitor, crestor, plavix, symbicort, rivotril, cipralex, duphaston…). PK_TESTS 38 → **104** (ferritin, hb
electrophoresis, hcv pcr, sgpt, t3 t4, prolactin, amh, semen analysis, pap smear, troponin i, dexa scan, anomaly
scan…). 729 distinct terms in SLOTS. Urdu spellings also feed `to_english` (3,4xx spellings); collision check vs
label raw text: only genuine mentions. HELD_OUT unchanged (consider holding out a few new brands for the
unseen-term test).

### 13.6e Gemini quota lesson (2026-10-27)
Free tier is still **20 requests/day per project per model** (gemini-3.8-flash; resets 12:00 PKT = midnight Pacific).
On 26–27 Oct Gemini was overloaded (503 / no answer even to "Say OK", both keys) and `_post`'s default 20 retries
burned the day's 20 requests on one batch → only ~1–5 batches/day. Fix: `label()` calls `_post(..., retries=2)` and on
overload/timeout prints "Gemini is busy" and ends the run (run_dataset.sh loop retries every 30 min); the daily-
limit message now prints Gemini's text. Mismatched batches ("answers do not match the clips") also cost a request.
**2026-10-28: the repeated "mismatch at clip 0" = Gemini REFUSED the batch** (empty answer, promptFeedback
`blockReason: OTHER`, 0 output tokens, ~82k audio tokens read). Same first 250 clips every run → wasted a request each
try. Now: a refused batch goes to `dataset/blocked.jsonl` (id, batch size), the next batch follows; later
`python -m medquill.dataset.youtube label --blocked` re-labels set-aside clips in batches of 25 → 5 → 1. First blocked batch
(13:43): 10 videos (belly fat/heart, detox exercises, "ONE capsule a day and avoid dialysis", Centrum review, IVF…) —
no obvious trigger. `_post` keeps `last_finish` (finish reason, usage, promptFeedback) for diagnosis.
Labelling: `./label.sh` (foreground, every 2 min while busy) or the background loop (`run_dataset.sh loop`, now every
2 min; `BUSY_PAUSE_MIN` = 2, `MAX_FAILED_PER_DAY` = 10, no requests after "daily limit" until 12:00).
Attempt log `data_yt/gemini_attempts.tsv` (PKT time, ok/busy/no answer/mismatch/daily limit; 27 Oct entries
reconstructed from label.log, approximate times). After busy/no answer, `label()` sends nothing for
`BUSY_PAUSE_MIN` = 60 min. Expectation: 12:00–18:00 PKT (US night, quota just reset) least busy — verify from the log.

### 13.6a Review decisions (2026-10-26 evening)
User reviewed 49 clips by ear, then asked Claude to finish ("I am tired, do it by yourself"). Claude decided the
other 161 by reading the text, rows tagged `"by": "claude (read the text)"` in review.jsonl (user rows have no
"by"). User's standard, applied by Claude: greetings / self-introductions / "آج کی video میں…" topic announcements /
"watch till the end" / outros and prayers → irrelevant; clips with real medical content → ok even with "video" or
"رابطہ" (contact your doctor); ads → promotion; ALL Gemini–omni-ft disagreement clips and length rejects →
mismatch (user marked every one they heard that way), except non-medical personal/religious talk → irrelevant.
Result: 57 ok, 58 irrelevant, 39 mismatch, 7 promotion. NEXT: when `agree` finishes, new disagreement clips
(CER > 0.5) appear as candidates → decide them with the same standard (mismatch).

### 13.6b Dataset metadata for the paper (user's request 2026-10-26; Claude decided scope)
Done/planned: timestamps (already in clips.jsonl: video, start_s, end_s), **topic tags**, **speaker IDs**, **gender**
and **role** per speaker. NOT done on purpose: age, region, ethnicity (cannot be inferred reliably; ethics).
- `python -m medquill.dataset.youtube topics` → `dataset/topics.jsonl` {video, title, topics}: keyword regexes `TOPICS`
  (22 topics incl. medicines, home & herbal remedies, healthcare & medical education; title first, channel name
  as fallback; `NON_MEDICAL` regex and `NEWS_CHANNELS` → "non-medical"), overridden by
  `dataset/topics_manual.jsonl` (471 videos the keywords left as "general health", tagged by Claude reading the
  titles). Now: 69 videos general health, 96 videos / 14.6 h non-medical (news, trading vlogs, biology classes).
- `voices` → `dataset/voiceprints/<video>.npz` (TitaNet voiceprint + yin median pitch of the middle 10 s of every
  clip; nice 10; ~8 h for 197 h). `speakers` (`find_speakers`) → `dataset/speakers.jsonl` (per channel, average-
  linkage clustering, cosine ≥ 0.5; name chNNN_spkN, N=1 most speech; gender_auto from pitch > 165 Hz; role_auto
  doctor for the main voice of a doctor-like channel; `closest_train` for test speakers = voice-leakage check)
  and `dataset/clip_speakers.jsonl`. Queued via `data_yt/start_voices.sh` (waits for `agree`), log
  `data_yt/voices.log`. Test on 3 channels: Sabahat Khan consult → 2 female voices; NephChat 1 male (107 Hz).
- NEXT: speaker review page (gender + role per speaker with ≥ ~2 min, user confirms by ear; save to
  `dataset/speaker_review.jsonl`), then dataset statistics for the paper.

### 13.7 Numbers (2026-10-28 14:12 PKT)
Downloaded **320.5 h** of speech (315.5 train + 5.0 test), 91,109 clips, 4.1 GB, ~3,118 videos (16,034 listed incl.
1,191 medicine/test "terms" videos). Labelled 6,360 clips (23.6 h; 21.6 h accepted): **5,830 ok**, 159 promo + 22 promo
(hand), 89 irrelevant + 149 mismatch (hand/Claude review), 34 repeated, 77 empty (14:12 PKT). 250 clips set aside as Gemini-refused
(blocked.jsonl). Storage: 22 GB free; main disk 9 GB free.

### 13.8 Next steps for the benchmark
1. Hand-corrected test set: 300–500 clips of the test channels (and consultations) corrected by the team →
   build an editable version of the viewer that saves corrections (offered, not built).
2. ~~Gemini–omni-ft agreement filter~~ done on CPU (`agree`, §13.6 item 6); rerun for new labels.
3. Dataset card: publish video IDs + timestamps + corrected transcripts (YouTube audio cannot be redistributed).
4. Round 5 training (§10 item 3).

**2026-11-17:** Run 5 (V14, danyalahmad786 omni-urdu-train v2) completed: plan epoch 5.851 (kept). Kaggle: benchmark WER 0.286, real doctors 0.197; synthetic 0.024 (from 0.035), unseen 0.152 (from 0.162), English medical 0.230 (from 0.248). Log + schedule in data_yt/kaggle_v14out. Run 6 (omni-urdu-train v3) pushed 08:30 with `./train.sh`; it finishes the 6-epoch plan.
**2026-11-17 (later):** Run 6 (V15, omni-urdu-train v3) completed at plan epoch 6.0: Round 8's 6 epochs are done. Model downloaded with `data_yt/get_v15.sh` (get_kaggle_output.py now takes OWNER / NOTEBOOK / OUT_NAME env for the second account) to data_yt/kaggle_v15out; asr_engine model `omni-ft-v15`; local benchmark vs R6 / V12 / V13 in data_yt/bench_v15.log. Not installed yet.

# MedQuill: web app

A Next.js app around the fine-tuned speech model (`omni-ft`). The doctor picks or registers the
patient, starts a consultation, and talks with the patient. The app shows a live Urdu + English
transcript with Doctor/Patient labels. When the consultation ends it drafts the prescription. The
doctor reviews and saves it, then prints an A4 prescription slip or saves it as a PDF. Everything
runs on this laptop with no internet.

```
browser (mic) ──► Next.js (this folder, port 3000) ──► medquill/app/server.py (port 8765)
                     │  SQLite: data/app.db                 omni-ft int8 ONNX, Silero VAD,
                     │  audio:  data/audio/*.pcm            speaker labels, medquill/prescription/rules.py,
                     │                                      optional local LLM (llama.cpp)
```

## Run it

Two terminals, both started from the project folder (`~/Desktop/transcription`):

```bash
# 1. speech server (loads the models, ~20-30 s; wait for "speech server ready")
.venv-linux/bin/python -m medquill.app.server --llm   # rules + Qwen3.5-2B sentence labels (recommended)
.venv-linux/bin/python -m medquill.app.server         # or: rules only, no LLM

# 2. web app
cd web
npm install        # first time only
npm run dev        # then open http://localhost:3000
```

For daily use, `npm run build && npm start` is faster than `npm run dev`. Use Chrome, Edge or
Firefox on `localhost`, because browsers only allow the microphone on `localhost` or HTTPS.
Restart the speech server after changing any Python file.

## Screens

| Screen | Path |
|---|---|
| Dashboard: start a consultation (patient search / register), unfinished consultations, recently saved | `/` |
| New consultation: patient, microphone, Doctor/Patient labels | `/consultation/new` |
| Live consultation: transcript, mic level, terms detected so far, Pause / End (fits one screen) | `/consultation/[id]` |
| Review prescription: patient, vitals (BMI computed), all sections editable, Undo, Detect again | `/sessions/[id]/review` |
| Prescription saved: what was saved, print, next consultation | `/sessions/[id]/saved` |
| Session: recording player (click a line to hear it), transcript (never printed), prescription | `/sessions/[id]` |
| Past sessions, searchable by patient or date | `/sessions` |
| Patients: search, register, edit, visits | `/patients`, `/patients/new`, `/patients/[id]` |
| Settings: doctor voice, labels, microphone, slip header (clinic, doctor, title, footer) | `/settings` |
| Register doctor voice (~30 s reading) | `/register` |
| Printable A4 OPD slip (browser "Save as PDF"; untick "Headers and footers") | `/print/[id]` |

On a phone-sized screen the sidebar becomes a bottom tab bar.

## Prescription sections

These are defined once in `lib/rx.ts`: complaints, findings, diagnosis, medicines, tests, diet,
exercise and lifestyle, follow-up, and other instructions. Medicines the patient mentioned
themselves appear as "Patient asked for (not added)" and are only added if the doctor ticks them.
On the slip, complaints, findings, diagnosis and tests go under **Investigations / Diagnosis**.
Medicines, diet, exercise and follow-up go under **Prescription ℞**.

## How the draft is made

- **Rules** (`../prescription.py`) always run. They find medicine and test names in English, in
  Urdu script or misspelled, and doses in Urdu numbers, including corrections. They also find
  timing, complaints, vitals, and advice sentences. Medicines and tests come from the Doctor's
  lines only, and "X مت لیں" is never prescribed.
- **Local LLM** (`--llm`, `../llm_extract.py`): Qwen3.5-2B labels each of the doctor's sentences
  (finding, diet, lifestyle, follow-up, …) while the consultation is still going on. At the end
  it adds the sentences the rules missed. The model only labels the doctor's own words, so it
  cannot invent text, and the draft is ready immediately.
- **Measurements:** `../benchmark_rx.py`. On held-out consultations, rules alone score F1 0.79,
  and rules + 2B labels score 0.84.

## Data

- **Database:** `lib/db.ts` uses better-sqlite3 and creates and migrates the tables
  automatically: `patients`, `sessions`, `utterances`, `rx_items` and `settings`.
- **Location:** everything is stored in `web/data/`, which is git-ignored. Set `DATA_DIR` to move it.
- **Environment variables** (all optional): `ASR_URL` (default `http://127.0.0.1:8765`),
  `DATA_DIR`, and `VOICES_DIR` (where `doctor.npy` is; default `../voices`).
- **Testing:** use spare ports so it doesn't clash with a running app:
  `ASR_URL=http://127.0.0.1:8799 DATA_DIR=/tmp/x npx next start -p 3005`, with the speech server
  started using `--port 8799`.

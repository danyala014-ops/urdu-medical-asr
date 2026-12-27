# Urdu Medical ASR

Speech-to-text for doctor–patient conversations in **Urdu mixed with English**, running fully
offline on an ordinary laptop CPU.

Urdu speech is written in **Urdu script** and English words (medical terms, everyday English) in
**English letters**:

> ڈاکٹر صاحب، مجھے **chest pain** ہو رہا ہے جو **left arm** تک جاتا ہے

The model is Meta's [Omnilingual ASR CTC 300M](https://huggingface.co/facebook/omniASR-CTC-300M),
fine-tuned on public Urdu speech and exported to an int8 ONNX file (365 MB) that transcribes about
4× faster than real time on a laptop CPU (Intel i5-10310U, no GPU).

## Why fine-tune?

The stock Omnilingual model recognises Urdu well but writes it mostly in **Hindi (Devanagari)**
script, because spoken Urdu and Hindi sound almost the same, and it writes English words in Urdu
or Hindi script. The earlier workaround (`omni-urdu`) re-spells the output into Urdu with rules
(`medquill/asr/devanagari_to_urdu.py`). The fine-tuned model (`omni-ft`) writes Urdu and English correctly by itself.

## Results

WER = word error rate, CER = character error rate (lower is better).

| Test set | Stock + Urdu rules (`omni-urdu`) | **Fine-tuned (`omni-ft`, round 4)** |
|---|---|---|
| Urdu + English, everyday speech (30 UrduSpeech clips) | WER 58.0% · CER 42.6% | **WER 35.8% · CER 21.0%** |
| 15 read doctor–patient sentences (own voice) | WER 24.6% · CER 23.7% | **WER 9.4% · CER 4.2%** |
| 13 more doctor–patient sentences (own voice) | WER 31.4% · CER 30.5% | **WER 10.3% · CER 4.6%** |
| Real English medical speech, many speakers (150 clips) | – (stock model: WER 39.3%) | **WER 23.7% · CER 9.8%** |
| Formal pure Urdu (30 FLEURS clips) | **WER 34.6% · CER 12.1%** | WER 35.1% · CER 17.4% |

On formal pure Urdu the fine-tune writes English loanwords such as *modern* or *infection* in
English letters while the references use Urdu script, which counts as character errors.

Known weaknesses: medical terms never seen in training are spelled by sound (*pericarditis* →
*pericardites*; 16% exactly right on 28 held-out terms), and aspirated Urdu letters are sometimes
dropped (کھانسی → خانسی). Tested mainly on one speaker's voice so far.

## Setup

Python 3.12+ on Linux or Windows.

```bash
git clone https://github.com/danyala014-ops/urdu-medical-asr.git
cd urdu-medical-asr
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Get the fine-tuned model** (too large for the repository): download `omni-urdu-ft.zip` from
this repository's **Releases** page and unzip it so that you have

```
models/omni-urdu-ft/model.int8.onnx
models/omni-urdu-ft/tokens.txt
```

Other models (`omni`, `omni-urdu`, Whisper, …) are downloaded from Hugging Face with
`python -m medquill.tools.download_model <repo-id>`; the error message tells you the exact command.

## Usage

```bash
python -m medquill.app.live_transcribe --model omni-ft                 # live microphone, Ctrl+C to stop
python -m medquill.app.live_transcribe --list-devices                  # list microphones
python -m medquill.app.live_transcribe --model omni-ft --device 2      # use microphone #2
python -m medquill.app.live_transcribe --model omni-ft --file clip.wav # transcribe a recording
python -m medquill.evaluation.benchmark eval_sets/urduspeech_codeswitched --models omni-urdu,omni-ft   # WER/CER
```

Live sessions are saved under `transcripts/` (audio + text per sentence; not tracked by git).

### Recording a test set

```bash
python -m medquill.dataset.record_test_set ali        # shows each sentence of eval_sets/pakistan_rx_sentences.txt, records it
python -m medquill.evaluation.benchmark eval_sets/pakistan_rx_ali --models omni-ft-round3,omni-ft
```

Each sentence is recorded until a short pause and saved as `<nn>.wav` + `<nn>.txt` (reference).
The 20 default sentences are Pakistani prescriptions: brand names (Panadol, Augmentin 625, Risek),
local lab tests (CBC, LFT, HbA1c, Typhidot) and diet advice. Recordings are not tracked by git.

### Doctor / Patient labels

Register the doctor's voice once (read the passage shown, ~30 s):

```bash
python -m medquill.asr.speakers                   # or: python -m medquill.asr.speakers --file doctor.wav
python -m medquill.asr.speakers --check clip.wav  # test: Doctor or Patient?
```

From then on `medquill/app/live_transcribe.py` labels every line `Doctor:` or `Patient:` (`?:` for very short
lines), so medicines and tests can be taken from the doctor's lines only and a patient's own
suggestions kept apart. It uses a 39 MB speaker model (NVIDIA TitaNet-Small, downloaded on first
use, ~90 ms per line on CPU). Unclear lines count as Patient, so a patient is not mistaken for the
doctor. In simulated consultations (author's voice vs 60 other speakers) 93% of lines were labelled
correctly; errors were short doctor lines labelled Patient. `--no-speakers` turns it off. The
voiceprint is stored in `voices/doctor.npy` (personal data, not tracked by git).

## Training

`medquill/training/train_omni_kaggle.py` trains the model on a free Kaggle GPU:

1. Kaggle notebook settings: **Accelerator = GPU T4**, **Internet = On**.
2. **Add Input** → search *Medical Speech, Transcription, and Intent* (paultimothymooney) → Add.
   To continue from an earlier run, also add that notebook's output (it contains `omni-urdu-ft-hf/`).
   Optional: **Add-ons → Secrets → `HF_TOKEN`** avoids Hugging Face download rate limits.
3. Paste the whole file into one cell and click **Save Version → Save & Run All** (about 4 hours).
4. Download `omni-urdu-ft.zip` from the link printed at the end.

Training data:

- **Real Urdu/English speech:** 8,000 clips from [UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech)
  (50% standard Urdu, 40% Urdu–English code-switched, 10% Pakistani English), health-related
  clips first. Only these clips are downloaded, never the whole corpus.
- **Synthetic medical speech:** 6,500 doctor–patient sentences from `medquill/dataset/medical_sentences.py`
  (416 English medical terms, including ~110 Pakistani brand names, ~40 lab tests as Pakistani
  labs name them, doses and diet advice), voiced with Meta's MMS Urdu and English text-to-speech. The Urdu
  voice reads English terms written in Urdu script (so it says *diabetes* the way Pakistani
  doctors do) while the label keeps them in English letters, so the model itself learns to
  write `diabetes`, `palpitations`, `angiography`, …
- **Real English medical speech:** 2,000 clips of many people describing symptoms
  (Kaggle *Medical Speech, Transcription, and Intent*, Figure Eight).
- **Augmentation:** random speed (0.9–1.1×) and background noise.

The script reports before/after results on hand-corrected real speech, unseen synthetic medical
sentences, 28 medical terms held out of training (to measure spelling of never-heard words) and
real English medical speech. It exports `model.int8.onnx` + `tokens.txt` (what `medquill/asr/engine.py`
loads) and the full-precision model `omni-urdu-ft-hf/`, from which the next round continues.
The notebook fetches `medquill/dataset/medical_sentences.py` from this repository, so push changes to it first.

## Project structure

```
transcription/
├── app.sh  progress.sh  label.sh  correct.sh  review_preview.sh   one-command scripts
├── run_dataset.sh  upload_data.sh  train.sh  awake.sh             (see docs/COMMANDS.txt)
├── medquill/              all Python code (run modules with  python -m medquill.<folder>.<module>)
│   ├── paths.py           every project folder, in one place
│   ├── asr/               speech recognition
│   ├── app/               speech server for the web app + terminal live transcriber
│   ├── prescription/      transcript -> draft prescription
│   ├── dataset/           YouTube dataset, synthetic sentences, label review, test-set tools
│   ├── training/          Kaggle fine-tuning
│   ├── evaluation/        benchmarks
│   └── tools/             small utilities
├── web/                   Next.js app (the product)
├── docs/                  handoff, documentation, command list, PDF reports
├── eval_sets/             audio test sets + prescription test cases
├── vocab/                 editable term lists
└── models/ results/ transcripts/ voices/ logs/ data_yt/     local data (git-ignored)
```

| Module | Purpose |
|---|---|
| `medquill/asr/engine.py` | Loads any model by name (`load_asr("omni-ft")`) and transcribes audio; post-processing for the fine-tune (one script per word, filler removal) |
| `medquill/asr/devanagari_to_urdu.py` | Re-spells Hindi-script output into Urdu script (used by `omni-urdu`) |
| `medquill/asr/english_terms.py` + `vocab/english_terms.txt` | Medical English terms written in Urdu script → English letters |
| `medquill/asr/speakers.py` | Doctor voice registration and Doctor/Patient labels for each line (speaker embeddings) |
| `medquill/asr/microphones.py` | Microphone listing and selection |
| `medquill/app/server.py` | Local speech server used by the web app (`./app.sh` starts it) |
| `medquill/app/live_transcribe.py` | Live microphone transcription in the terminal, with voice-activity detection |
| `medquill/prescription/rules.py` | Keyword-rule prescription draft |
| `medquill/prescription/llm.py` | Local LLM (llama.cpp) that labels the doctor's sentences for the draft |
| `medquill/dataset/youtube.py` | YouTube real-speech dataset: download, Gemini labels, review, stats, progress page |
| `medquill/dataset/medical_sentences.py` | Synthetic doctor–patient sentences (Urdu + English medical terms) for training |
| `medquill/dataset/review_preview.py`, `correct_test_set.py` | Browser pages to recheck labels and hand-correct test clips |
| `medquill/dataset/record_test_set.py` | Records a test set sentence by sentence (wav + reference txt) |
| `medquill/training/train_omni_kaggle.py` | Fine-tunes Omnilingual 300M on Kaggle and exports the int8 ONNX model (self-contained) |
| `medquill/training/kaggle_data.py`, `kaggle_train.py` | Upload new clips to Kaggle; start the next training run |
| `medquill/evaluation/benchmark.py` | Scores speech models on a test folder (WER, CER, Urdu CER, English words kept, speed) |
| `medquill/evaluation/benchmark_rx.py` | Scores prescription extraction on test consultations |
| `medquill/tools/show_urdu.py` | Shows Urdu/English text right-to-left (`urdu_view.html`, VS Code Live Preview or `--browser`) |
| `medquill/tools/download_model.py` | Downloads a Hugging Face model with a progress readout |
| `eval_sets/` | Two 30-clip test sets with reference transcripts (see `eval_sets/README.md`) |

## Data and licences

- Code in this repository: [MIT](LICENSE).
- Base model: Meta Omnilingual ASR CTC 300M, Apache-2.0
  (weights via the Hugging Face port `ilhanemirhan/omniASR_CTC_300M`).
- Training and code-switched test data: UrduSpeech, CC-BY-4.0 (Haq et al., 2026, arXiv:2605.17846).
- Pure-Urdu test data: Google FLEURS, CC-BY-4.0.
- Synthetic training speech: Meta MMS Urdu and English TTS (`facebook/mms-tts-urd-script_arabic`,
  `facebook/mms-tts-eng`), CC-BY-NC-4.0, so models trained with it are for non-commercial use.
- Real English medical speech: Kaggle *Medical Speech, Transcription, and Intent* (Figure Eight);
  no explicit licence is given, so it is used for training only and not redistributed.
- Speaker model for Doctor/Patient labels: NVIDIA NeMo TitaNet-Small (ONNX from sherpa-onnx), under
  the NeMo Toolkit licence per NVIDIA NGC; downloaded at first use, not redistributed here.
- No patient or hospital audio is used anywhere in this project.

The fine-tuned model is a derivative of the Apache-2.0 base model trained on CC-BY-4.0 data: when
you redistribute it, keep the Apache-2.0 notice and credit UrduSpeech.

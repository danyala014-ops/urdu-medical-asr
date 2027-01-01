# Urdu Medical Speech Recognition: Project Documentation

**Author:** Danyal Ahmad · **Type:** Final Year Project · **Last updated:** 26 October 2026
**Code:** https://github.com/danyala014-ops/urdu-medical-asr (MIT licence)

This document records what was built, why, how it was trained and evaluated, and what the results
are. It is the source for the project docs/report/thesis and is updated after every milestone.

---

## 1. Problem

Doctors and patients in Pakistan speak **Urdu mixed with English**, especially for medical terms:

> ڈاکٹر صاحب، مجھے **chest pain** ہو رہا ہے جو **left arm** تک جاتا ہے

A useful transcription system for this setting must:

1. write **Urdu in Urdu script** and **English words in English letters**;
2. recognise **medical vocabulary** (diseases, medicines, tests, procedures);
3. run **offline on an ordinary laptop CPU** (no GPU, no cloud, so patient audio never leaves the device);
4. be **small** compared with typical speech-recognition models.

Existing open models fail on point 1: Meta's Omnilingual ASR recognises Urdu speech well but writes it
mostly in **Hindi (Devanagari) script**, because spoken Urdu and Hindi sound almost the same, and it
writes English terms by sound in Urdu or Hindi script.

## 2. Objectives

- Fine-tune a small multilingual speech model so that it writes Urdu and English correctly **by itself**,
  without hand-written conversion rules or external word lists.
- Keep the model deployable on a laptop CPU (target: a few hundred MB, faster than real time).
- Measure progress honestly on public test sets and on the author's own medical recordings.
- Turn the model into a usable clinical tool: an offline application in which the doctor records a
  consultation, gets a draft prescription built from the doctor's own words, reviews it, and prints a
  standard prescription slip, with patient records kept on the laptop.
- Keep every added component small enough for a low-end laptop (CPU only, limited RAM and disk).

## 3. System overview

```
microphone / audio file
        │  16 kHz mono
        ▼
voice-activity detection (Silero VAD) ── splits speech into utterances (live mode)
        │
        ▼
fine-tuned Omnilingual CTC 300M, int8 ONNX (onnxruntime, CPU)
        │  character probabilities (9,812 characters)
        ▼
greedy CTC decoding + one-script-per-word + filler removal ("uh", "um")
        │
        ▼
transcript: Urdu script + English letters ──► saved per session (audio + text)
```

Each finished utterance is also labelled **Doctor** or **Patient** by voice (§9a), so that later
steps can take the prescription from the doctor's words only.

The transcript then feeds a **prescription draft** (keyword rules, optionally helped by a small
local language model, §9b) inside a **web application** (§9b) that stores patients, consultations,
audio and prescriptions in a local database and prints the prescription slip.

Main programs: `medquill/app/live_transcribe.py` (live microphone), `medquill/asr/speakers.py` (doctor voice registration and
Doctor/Patient labels), `medquill/evaluation/benchmark.py` (evaluation), `medquill/app/server.py` (speech server for the app),
`medquill/prescription/rules.py` (rule-based prescription draft), `medquill/prescription/llm.py` (local language model),
`medquill/evaluation/benchmark_rx.py` (prescription evaluation), `web/` (the application),
`medquill/training/train_omni_kaggle.py` (training on Kaggle), `medquill/dataset/medical_sentences.py` (synthetic training sentences),
`medquill/asr/engine.py` (model loading and decoding).

## 4. Model choice

| Option | Size | Decision |
|---|---|---|
| Whisper large-v3-turbo (+ LoRA adapter, tried first on 128 clips) | 1.6 GB (809M parameters) | Rejected: too large/slow for the laptop CPU goal |
| **Meta Omnilingual ASR CTC 300M** | **1.3 GB fp32 → 365 MB int8** (325M parameters) | **Chosen:** small, CPU-friendly CTC model, 1,600+ languages incl. Urdu, Apache-2.0 |

- Base model: https://huggingface.co/facebook/omniASR-CTC-300M (training uses the Hugging Face
  Wav2Vec2ForCTC port `ilhanemirhan/omniASR_CTC_300M`, verified against Meta's official model before every run).
- Architecture: wav2vec2-style encoder (24 transformer layers, 1024 dimensions) with a character-level
  CTC output over 9,812 characters (Urdu, English, Devanagari and many other scripts).
- Deployment: exported to ONNX and dynamically quantised to int8 (365 MB), real-time factor 0.20–0.30
  on an Intel i5-10310U laptop (3–5× faster than real time).

## 5. Data

### 5.1 Datasets

| Dataset | Link | Licence | Role |
|---|---|---|---|
| **UrduSpeech** (ASLP-lab): 156 h of Pakistani Urdu from YouTube and PTV, with hand-corrected benchmark. Subsets: standard Urdu (US-Std), Urdu–English code-switched (US-CS), Pakistani-accented English (US-EngPk) | https://huggingface.co/datasets/ASLP-lab/UrduSpeech · paper arXiv:2605.17846 | CC-BY-4.0 | training, validation, code-switched test |
| **Synthetic medical speech**: doctor–patient sentences from `medquill/dataset/medical_sentences.py`, voiced with Meta MMS text-to-speech (Urdu; English from round 4) | https://huggingface.co/facebook/mms-tts-urd-script_arabic · https://huggingface.co/facebook/mms-tts-eng | CC-BY-NC-4.0 (TTS) | training (medical vocabulary) |
| **Google FLEURS** (Urdu, ur_pk): formal read speech | https://huggingface.co/datasets/google/fleurs | CC-BY-4.0 | test only |
| **Own recordings**: 15 + 13 doctor–patient sentences read by the author | not published | own data | test only |
| **Medical Speech, Transcription, and Intent** (Figure Eight): ~8.5 h of English symptom descriptions by many speakers | https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent | no explicit licence | round 4 training (269 clips) and test (150 clips) |

No hospital or patient audio was used. Only the selected UrduSpeech clips are downloaded for
training (never the full ~100 GB corpus).

### 5.2 Preparing labels

UrduSpeech transcripts already write Urdu in Urdu script and English words in English letters. Labels
are normalised to the model's character set: English lower-cased, Urdu diacritics removed (the model
writes Urdu without them), punctuation replaced by spaces.

### 5.3 Synthetic medical speech

Real medical speech in Urdu is not available, so medical sentences are generated and voiced:

- About 50 Urdu sentence patterns ("ڈاکٹر صاحب، مجھے {duration} سے {symptom} کی شکایت ہے") filled from lists
  of symptoms, diseases, medicines, tests, procedures, findings and vital signs.
- **Trick:** the Urdu voice reads each English term written in Urdu script (ڈائبیٹیز), so it is pronounced
  the way Pakistani doctors say it, while the training label keeps the English spelling (`diabetes`).
  The model therefore learns: this sound → `diabetes`.
- Variety: random speaking rate (0.85–1.15×), voice style, pitch shift (±3 semitones, 70% of sentences).
- Round 3: 2,500 sentences, 127 English terms. Round 4: 6,500 sentences, 264 terms, plus an English
  voice, and 28 terms held out of training to test never-heard words.
- Round 5 (prepared): Pakistani prescription vocabulary, because doctors and patients in Pakistan
  mostly use **brand names** and local lab-test names, and Round 4 showed that words never heard in
  training are rarely written exactly (16%). Added: ~110 common Pakistani brands (Panadol, Augmentin,
  Risek, Flagyl, Glucophage, Concor, Surbex Z, …), ~40 lab tests as Pakistani labs name them (LFT, RFT,
  HbA1c, ESR, CRP, Typhidot, Widal, Dengue NS1, HBsAg, Anti HCV, urine RE, …), doses written as digits
  but spoken as Urdu numbers ("500 mg" ← پانچ سو ملی گرام), dose/timing phrases (آدھی گولی، صبح شام،
  پانچ دن تک) and diet advice (چینی بند، نمک کم، low salt diet, bed rest), with 20 prescription-style
  sentence patterns including patient self-medication and doctor negation ("X کی ضرورت نہیں"). Total
  416 English terms; 48 held out (20 of them Pakistani). In 6,500 training sentences every trained
  brand/test occurs at least 18 times. The brand list was compiled for this project and should be
  checked by a pharmacist or doctor.
- A matching **real-voice test set** (20 Pakistani prescription sentences, `eval_sets/pakistan_rx_sentences.txt`,
  recorded with `medquill/dataset/record_test_set.py` by the author and volunteers) measures whether this transfers
  from synthetic to real voices.

### 5.3a Real speech labelled automatically (in progress, from 23 October)

Rounds 3–4 showed that more synthetic speech brings smaller gains; the model needs more *real*
Pakistani voices speaking about health. Public Pakistani medical videos (doctors explaining
diseases, health programmes) are a source of such speech, but they have no transcripts, and
transcribing hours of audio by hand is not feasible. The plan is to label them with a larger
cloud model (a "teacher") and train the small offline model on those labels.

**Choosing the teacher.** Google Gemini was tested on the 30 hand-corrected code-switched UrduSpeech
clips (the same test set as in §8), with an instruction to write Urdu in Urdu script and English
words in English letters, without translating:

| Model | WER | CER | English kept |
|---|---|---|---|
| This project's model (Round 4) | 35.8% | 21.0% | 57.1% |
| **Gemini 3.8 Flash** (teacher) | **17.1%** | **12.0%** | **83.2%** |
| Gemini 3.5 Transcribe | not usable: ignores instructions and writes English words in Urdu script (impose → امپوز) | | |
| Whisper large-v3-turbo (open source, Urdu mode) | 144.0% | 128.7% | 7.5% |
| Deepgram Nova-3, Urdu | 45.3% | 37.2% | 0.0% (every English word in Urdu script) |
| Deepgram Nova-3, multilingual | 80.3% | 62.1% | 77.6%, but Urdu written in Hindi script (25 of 30 clips) |
| Deepgram Nova-3 Medical (English only) | 79.4% | 74.5% | 74.5% (the Urdu is lost) |
| Gemma 4 E4B (open model, run on Kaggle) | 41.9% | 32.4% | 81.4% (some Urdu in Hindi script) |
| Gemma 4 E2B (open model) | 71.0% | 57.7% | 72.7% |
| Gemma 4 12B, 4-bit (open model) | 73.2% | 58.5% | 23.0% (paraphrases/translates instead of transcribing) |

Open models that could run free on Kaggle were also tested (Gemma 4 with audio input): the best, E4B, keeps
English words in English letters well but makes more errors than the project's own model, so its labels would
not help. YouTube's own automatic captions were checked too: they treat Urdu as Hindi and write everything,
including English words, in Hindi script, so they are not usable as labels either.

Whisper was tested as a free, local alternative and is not usable as a teacher here: on several clips it
repeats one word in a loop (148 words for a 19-word clip), invents text, and writes English words in Urdu
script (listener → لسنر).

**Teacher change (30 November).** From 21 November the free Gemini 3.8 Flash answered only "high demand"
errors. The other free Gemini models were tested on the same 30 clips: the Flash-Lite models wrote Urdu in Roman
letters (WER 54.4% and 66.3%) and were rejected; **Gemini 3 Flash (preview)** reached **WER 13.0%, CER 11.5%,
English kept 91.3%**, better than 3.8 Flash on every measure, and became the teacher for the remaining clips.
Its labels are stored separately and checked by hand (listen, then accept, correct or reject each clip) before
they are used for training. It needs smaller batches (250 clips), because it spends part of its output budget
on reasoning before writing the transcripts.

Gemini makes about half the errors of the project's model, so its transcripts can serve as training
labels. As they still contain errors (about one word in six), clips where the teacher and the
project's model disagree strongly will be dropped, and the test set will be corrected by hand and
taken from channels never used in training. Only public audio is sent to the cloud service, never
consultation or volunteer recordings. Several clips are sent per request (20 clips, answered as a
numbered list), which keeps the work within the free usage limits.

**Collection (`medquill/dataset/youtube.py`).** About 190 searches for Urdu health topics found Pakistani doctor,
clinic and health-platform channels; a 2-minute sample of each was transcribed by the project's model to
check that it is continuous Urdu speech (with or without English), not music or pure English. 122
channels passed; 8 Indian channels (Hindi vocabulary) and homeopathy, religious and English-only channels
were then removed by hand. At most **3 hours per channel** are downloaded, so that the data contains many
different voices (≈114 channels, ≈340 hours). Speech is cut into 2–20 s clips at pauses (Silero VAD) and
stored as compressed Opus audio (~12 MB per hour of speech). Three channels (a nephrologist, a
gynaecologist and a general physician, 2 hours each) are kept entirely for testing, and videos in which
these doctors appear as guests on other channels are never used for training.

**Doctor–patient conversations.** Real consultations are what the application hears, so they are taken
without any hour limit. They are rare on YouTube (patient privacy). Candidate videos (live OPD, live
consultation, patient interview, therapy session, TV programmes with live callers) were checked
automatically for two voices with the project's speaker model (TitaNet voiceprints of each speech segment,
grouped by similarity; a voice counts if it has at least 15% of the speech), and then reviewed by hand.
Of 94 candidates, 11 real health conversations (~4.3 h) were kept: a live online consultation, a live
caller programme on diabetes, an Urdu therapy-session demonstration, TV morning-show episodes in which
callers ask doctors about their problems, and live eye-care and health Q&A programmes.

**Label rule.** Training labels write every English word in English letters, as in the synthetic data.
Gemini did not follow this consistently: the same word (infection, pressure, operation) came out in
English in one run and in Urdu script in the next, even with an explicit instruction and example. The
labels are therefore made consistent afterwards by converting English words written in Urdu script to
English letters (the project's medical term lists plus words collected by reading through all 8,311
different Urdu-script words of the labels; 3,227 spellings in total), skipping spellings that are also
ordinary Urdu words (e.g. کف phlegm/cough, ریش beard/rash, ساس, بیٹا). Such words are converted only where
the neighbouring English word makes the meaning certain ("warm اپ" → warm up, "sugar لو" → sugar low,
"ویٹ gain" → weight gain), and short words inside English sentences only when an English word stands on
both sides ("because اف you آر having آ family history" → "because if you are having a family history").
Gemini's original text is kept beside the converted one.

**Cleaning.** Clips are left out of training when the label is empty or not speech, contains Hindi
script, does not fit the clip's length, or repeats itself; when at least half of its 4-word phrases occur
in three or more different videos (a channel's own advertisements, recurring intros and outros); and when
it is promotional or channel talk (subscribe/like/share, contact numbers, appointments, WhatsApp, links,
the doctor introducing themselves, "in today's video…/see you in the next video"). The filters were tuned
so that medical uses of the same words remain ("potassium channel blockers"). Clips in Punjabi (16 clips, Pakistani patients mixing Punjabi
with Urdu) are kept on purpose, since real patients speak this way.

**Spelling standard.** For a usable benchmark the same word must always be written the same way. English
words follow American spelling as in the synthetic data (anemia, tumor), hyphens are written as spaces
("x ray"), split compounds are joined (antibiotics) and Gemini's few typos are corrected; checking every
English word against a dictionary left 282 unknown words, nearly all correct medical terms and drug names.
Urdu is standardized: Arabic letter forms → Urdu letters, digits as 0–9, helper verbs written apart
("ہو جاتا"), the madd restored where Gemini dropped it (اپ → آپ, اج → آج) except where the shorter form is a
different word (اٹھ/آٹھ), and one spelling for variants (لیے, کیجیے, چاہییں). 1,270 labels were standardized.

**Metadata.** Every clip keeps its YouTube video ID and start/end time (the published dataset will consist of
these plus the transcripts, since the audio itself cannot be redistributed). Each video carries topic tags
(22 topics such as women's health and pregnancy, diabetes, heart, mental health, medicines, and non-medical),
assigned by keywords in the title and, where these found nothing, by reading the title. Each clip gets an
anonymous speaker ID from voiceprint clustering within its channel; per speaker, gender is suggested from voice
pitch and the role (doctor, patient, host, caller) from the channel, both confirmed by a team member listening
to samples. Age, region and ethnicity are not recorded, because they cannot be inferred reliably from a voice
and inferring them about identifiable people raises ethical concerns. Voiceprints are also used to check that
no test-set speaker appears in the training data.

**Hand review.** Clips that the filters are unsure about (promotion caught only by weak words such as
"appointment" or "my name is", repeated phrases without advertising words, length mismatches, and strong
disagreement with the project's model) are listed on a local review page where a team member listens and
marks each one OK, promotion, irrelevant or not matching the audio. These decisions override the filters;
by 28 October all 351 such clips were decided (part by ear, the rest by reading the text with the same rules:
real medical content is kept, greetings/introductions/topic announcements are irrelevant, app/course/appointment
plugs are promotion, and every strong disagreement or length mismatch is excluded). Clear channel talk (subscribe, like/share, links, WhatsApp, oladoc advertisements) is removed automatically.

**Agreement check.** Claude cannot listen to audio, and hand-checking thousands of clips is not possible,
so every accepted label gets a second opinion: the project's own model transcribes the same clip and the
character error rate between the two transcripts is computed. The project's model alone has about 21% CER,
so a clip where the two differ far more than that points to a label that does not match its audio (Gemini
skipped or invented speech, music, another language). On a first sample of 50 clips the median difference
was 7% and the largest 21%, all caused by the project model's own spelling mistakes, i.e. the Gemini
labels were accurate.

**Labelling speed.** The free Gemini tier allows 20 requests per day per project; sending 250 clips (~53
minutes of speech) per request with numbered answers labels about 15–17 hours of speech per day. Each
batch is rejected unless the answer numbers match the clips exactly, and spot checks against the project's
own model showed no misplaced labels.

**Status (28 October).** 320 hours downloaded (315 h training, 5 h test), including 1,191 Pakistani
medicine and lab-test videos; 6,360 clips labelled (23.6 h), of which 5,830 passed all checks including the hand review (≈21.6 h).
Labelling slowed down on 26–28 October: the free Gemini model was overloaded for long periods, and one batch was
refused by Google's content filter. The labelling script now sets refused batches aside (and retries them later in
small groups), sends at most one request per try so that failed tries do not use up the 20 free daily requests,
and logs every request to find the hours when Gemini is least busy. Round 5 will be trained once ~50–70 hours
are labelled.

### 5.4 Data per training round

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| Real clips (Std / CS / EngPk) | 500 (175 / 250 / 75) | 2,000 (1,000 / 800 / 200) | 8,000 (4,000 / 3,200 / 800), 1,503 health-related first | same 8,000 as Round 3 |
| Real audio | 0.56 h (≈ 0.2 GB) | 2.24 h (≈ 0.8 GB) | 13.12 h (≈ 4.8 GB; 1.5 GB at 16 kHz) | 13.12 h |
| Clip length | 1–10 s | 1–10 s | 1–20 s | 1–20 s |
| Synthetic medical sentences | – | – | 2,500, Urdu voice, 127 terms (≈ 3.5 h, estimated) | 6,500: 5,000 Urdu voice + 1,500 English voice, 236 trained terms (28 more held out) |
| Real English medical speech | – | – | – | 269 clips (only 419 in the dataset pass the quality filter ≥ 3.5/5; 150 kept for testing) |
| Total training clips | 500 | 2,000 | 10,500 | 14,769 |
| Validation | 100 hand-corrected clips | 100 | 100 + 150 synthetic medical | 100 + test sets in §8 |

Hours are exact sums of clip durations (selection replayed with the training seed), except the
synthetic estimate.

## 6. Training method

- Platform: Kaggle notebook, one NVIDIA T4 GPU (free tier, 6 GPU hours per week).
- Full fine-tuning with CTC loss; convolutional feature encoder frozen; fp16 mixed precision.
- 16 clips per optimiser step (batch 2–4 with gradient accumulation); warm-up 10% of steps.
- SpecAugment time masking (p = 0.05); round 3 adds speed perturbation (0.9–1.1×) and background noise (SNR 10–30 dB).
- Best epoch chosen by character error rate on hand-corrected validation clips.
- After training: export to ONNX (opset 17) → dynamic int8 quantisation of matrix multiplications.
- From round 4 the full-precision model is also saved so the next round continues training from it.

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| Epochs / learning rate | 5 / 3e-5 | 5 / 3e-5 | 4 / 5e-5 | 4 / 5e-5 |
| Clips per optimiser step | 16 | 16 | 16 | 16 (batch 2 × 8 accumulation) |
| Training time (T4) | 4 min | not recorded | 79 min (2,628 steps) | ≈ 3,696 steps; whole run 3 h 5 min incl. downloads and TTS (2 h 39 min GPU quota) |

## 7. Evaluation

**Metrics** (`medquill/evaluation/benchmark.py`): WER (word error rate) and CER (character error rate), punctuation and
case ignored; **English kept** = share of the reference's English words written correctly in English
letters; RTF = processing time ÷ audio length.

**Test sets:** own voice set 1 (15 medical sentences), own voice set 2 (13 new medical sentences),
UrduSpeech code-switched benchmark (30 clips not used in training or validation), FLEURS formal Urdu (30 clips).

**Baselines:** the stock model, and the stock model + rule-based Hindi→Urdu conversion
(`medquill/asr/devanagari_to_urdu.py`), the project's earlier pipeline.

## 8. Results

WER / CER in %, lower is better.

| Test set | Stock | Stock + rules | Round 1 | Round 2 | Round 3 | **Round 4** |
|---|---|---|---|---|---|---|
| Own voice set 1 | 28.7 / 30.1 | 24.6 / 23.7 | – | 21.1 / 10.4 | **8.8 / 4.1** | 9.4 / 4.2 |
| Own voice set 2 | 37.2 / 36.7 | 31.4 / 30.5 | – | 27.6 / 16.6 | 13.5 / 7.7 | **10.3 / 4.6** |
| UrduSpeech code-switched | 61.7 / 46.4 | 58.0 / 42.6 | 41.3 / 24.3 | 39.2 / 23.1 | 38.7 / 21.9 | **35.8 / 21.0** |
| FLEURS formal Urdu | 96.9 / 81.5 | **34.6 / 12.1** | 33.1 / 18.0 | 32.6 / 15.9 | 35.7 / 17.3 | 35.1 / 17.4 |

- English words kept: own voice set 1: 0% → 20% (rules) → 51% (round 2) → 83% (rounds 3 and 4);
  own voice set 2: 62.5% (round 3) → **72.5% (round 4)**; code-switched: 55.9% → 57.1%.
- **Current model since 17 Nov: Round 8 (V15), accuracy 82.9%** (100 − mean WER of the 4 sets; Round 6 79.6%):
  FLEURS 28.2 / 14.4, own voice set 1 5.8 / 3.5, own voice set 2 4.5 / 3.2, code-switched 29.9 / 20.1
  (English kept 52%), held-out real YouTube doctors (117 clips) 10.4 / 6.0 (Round 6: 14.7). The table above
  stops at Round 4; later rounds are in the timeline (§11).
- Round 4 (earlier current model): better on own voice set 2 and the code-switched set, equal on FLEURS,
  and 0.6 points worse on own voice set 1 (about one word). Words newly right include *knee replacement*,
  *spirometry*, *sugar*, *chest*, *admitted*; words lost include one *diabetes* and *follow up*.
- Measured on Kaggle during Round 4 (stock → Round 4):
  - medical terms exactly right on 150 synthetic sentences with trained terms: **0% → 89%**
    (Round 3 also 89%; same TTS voices as training, so optimistic);
  - **28 medical terms never seen in training**: 5% → 16% exactly right (CER 58.8% → 10.9%): the model
    gets close but rarely spells unseen terms exactly;
  - **real English medical speech by many speakers** (150 clips): WER 39.3% → **23.7%**, CER 23.7% → 9.8%.
- The fine-tuned models write **no Hindi (Devanagari) letters** on any test set.
- Model size unchanged by training: 365 MB.

**Example (own voice):**

| | Transcript |
|---|---|
| Correct | The patient was admitted yesterday, اور ابھی condition stable ہے۔ Please check his heart rate اور oxygen saturation ہر دو گھنٹے بعد۔ |
| Stock + rules | د پیشنٹ واز ایڈمٹڈ یسٹرڈے اور ابی بھی کنڈیشن tablet ہے پلیز چیک ہز ہارٹ ریڈ اور oxygen سیچوریشن ہر دو گھینٹے بعت |
| Round 3 | the patient was admitad jus terday اور ابھی بھی condition stable ہے please check his heart rate اور oxygen saturation ہر دو گھنٹے پعت |

## 9. Analysis

- **Script problem solved by training:** no conversion rules are needed any more.
- **Medical speech improved most** from round 2 to round 3 (own-voice WER 21.1% → 8.8%), after adding
  synthetic medical sentences and six times more real speech.
- **Round 4** (more terms, an English voice, real English medical speech) helped most on new sentences
  (own voice set 2: 13.5% → 10.3%) and real English medical speech; on the first own-voice set it was
  level with round 3. Gains are smaller than round 2 → 3, suggesting the next gains need *real* voices
  (volunteers) more than more synthetic data.
- **Unseen medical terms** are the main gap: the model gets them nearly right (CER 10.9%) but exactly
  right only 16% of the time, because it spells by sound (pericarditis → pericardites).
- **Formal pure Urdu (FLEURS) did not improve** (32.6–35.7% WER across rounds 1–4). The gap to the
  rules pipeline (CER 12.1%) comes partly from English loanwords ("modern", "infection") that the
  fine-tune writes in English letters while the references use Urdu script, and from many names and
  rare words. The round 2 → 3 change (32.6% → 35.7%) is *not* explained by loanwords (round 3 wrote
  fewer English-letter words: 39 vs 44 of ~870) and is small for a 30-clip test set (about 27 words);
  the training data is mostly conversational and medical, not formal news-style Urdu.
- **Remaining errors:** near-miss spellings of medical terms on a real voice (aspirin → asparin,
  troponin → proponin); terms never seen in training (pericarditis, colchicine); dropped aspiration
  in Urdu letters (کھانسی → خانسی).

## 9a. Doctor / patient labels (speaker recognition)

**Problem.** Patients sometimes name medicines themselves ("میں نے خود panadol لی تھی", "آپ augmentin
دے دیں"). If medicines and tests are extracted from the whole conversation, a patient's suggestion
could end up in the prescription.

**Method.** The doctor registers their voice once by reading a short Urdu/English passage
(~30 s of speech). A speaker-embedding model turns speech into a 192-number "voiceprint"; the
doctor's is stored on the laptop. Every utterance found by the voice-activity detector gets its own
voiceprint, and its cosine similarity to the doctor's decides the label: **Doctor** at 0.40 or more,
otherwise **Patient**; utterances under 1 s are marked "?". The threshold errs on the safe side:
an unclear utterance becomes Patient, so a patient is not mistaken for the doctor; at worst a
doctor's line is missed and the doctor adds it when reviewing the prescription.

**Model choice.** Four small open models (run with sherpa-onnx on CPU) were compared on the author's
voice against 60 other speakers from FLEURS and UrduSpeech: WeSpeaker ResNet34 (26 MB), 3D-Speaker
CAM++ (27 MB) and ERes2Net (38 MB), and NVIDIA NeMo TitaNet-Small (39 MB). All reached an equal error
rate of about 4% on whole clips. A harder test used short utterances (≥ 1 s, split by the
voice-activity detector as in the live app): 45 of the author's and 67 of other speakers. For each
model the "safe" cutoff was set just above the highest stranger score, so no other speaker is ever
called Doctor, and we measured how many of the doctor's utterances are still recognised:

| Model | Size | Time per utterance | Equal error rate | Doctor utterances recognised at the safe cutoff |
|---|---|---|---|---|
| **NVIDIA NeMo TitaNet-Small** | 39 MB | 70 ms | **4.5%** | **91.1%** (cutoff 0.40) |
| 3D-Speaker CAM++ | 27 MB | 70 ms | 8.9% | 80.0% (cutoff 0.51) |
| WeSpeaker ResNet34 | 26 MB | 166 ms | 8.9% | 57.8% (cutoff 0.82) |
| 3D-Speaker ERes2Net | 38 MB | 239 ms | 6.3% | 44.4% (cutoff 0.54) |

**TitaNet-Small** was chosen: lowest error, fastest, and its safe cutoff (0.40) is the one the app uses.

**Result.** In 10 simulated consultations (85 utterances; the author as doctor, public-dataset
speakers as patients) **93%** of utterances were labelled correctly, 2 were too short ("?"), and
every error was a short doctor utterance labelled Patient (the safe direction). Updating the
voiceprints during a consultation was also tried: same accuracy, but it introduced Patient→Doctor
errors, so it was not kept. In a full test through the live app (five alternating turns) all
labels were correct. Not yet tested on a real two-person recording with one microphone.

## 9b. Application: consultation, prescription and patient records

### 9b.1 Purpose and user flow
To use the speech model in a real consultation, an offline web application was built (`web/`). Its
screens follow two designed user flows (web and mobile wireframes):

1. **Start:** choose the patient (search by name, phone or patient ID) or register a new patient.
2. **Live consultation:** the microphone is recorded; each utterance appears as a transcript line
   labelled Doctor or Patient, with the medical terms found in it; a panel shows what has been
   detected so far.
3. **Review:** the drafted prescription is shown in sections next to the transcript; the doctor
   corrects names or doses, unticks wrong items, adds missing ones, fills in vitals, and confirms.
4. **Saved:** the prescription can be printed or saved as a PDF in the format of a hospital OPD slip.
5. **History:** past consultations and patients can be searched; a consultation can be replayed
   (clicking a transcript line plays that part of the recording).

The interface was revised with established usability principles: one main action per screen,
large touch targets (≥ 44 px), immediate feedback for every action, undo instead of confirmation
dialogs, a visible step indicator (Consultation → Review → Saved), and plain-language error messages
that say how to recover (e.g. when the speech server is not running). On a phone-sized screen it
switches to a bottom tab bar.

An accessibility check of every screen (January 2027) led to further changes. Text contrast was raised to at
least 4.5:1 (WCAG AA): white on the teal buttons from 3.7 to 5.5, hint text from 3.1 to 5.4, and the "Needs
review" label from 3.4 to 5.0. The smallest controls grew from 32 to 44 px. Transcript lines containing Urdu
are now always laid out right to left; before, a line beginning with an English medicine name was laid out left to
right, which changed its reading order.

### 9b.2 Architecture
Everything runs on the doctor's laptop; no audio or text leaves it.

| Part | Technology | Role |
|---|---|---|
| Browser | Web Audio AudioWorklet | Captures the microphone, resamples to 16 kHz, sends 0.5 s chunks |
| Web server | Next.js 16 (React, TypeScript, Tailwind) | Screens; stores audio and results; forwards audio to the speech server |
| Database | SQLite (better-sqlite3) | Patients, consultations, transcript lines, prescription items, settings |
| Speech server | Python (`medquill/app/server.py`) | Voice-activity detection (Silero), the fine-tuned model (int8 ONNX), Doctor/Patient labels (TitaNet), prescription draft |
| Language model (optional) | llama.cpp running Qwen3.5-2B (4-bit, 1.3 GB) | Labels the doctor's sentences during the consultation (§9b.6) |

**Data model.** `patients` (patient ID, name, phone, gender, birth year from age, city),
`sessions` (one consultation: patient, status recording/draft/saved, vitals, duration),
`utterances` (transcript line: speaker, text, start/end time), `rx_items` (prescription item:
section, name, detail, ticked or not) and `settings` (clinic and doctor details). The audio of each
consultation is stored as 16 kHz PCM next to the database.

### 9b.3 Prescription slip and privacy
The printed slip follows the layout of a real hospital OPD slip: clinic name; slip number and print
date; patient ID, name, city, gender/age, phone, doctor, visit date; dates of the last visits; a
vitals table (B.P, pulse, temperature, respiratory rate, height, weight, BMI computed from height
and weight); then two columns, **Investigations / Diagnosis** (complaints, findings, diagnosis,
tests advised) and **Prescription ℞** (numbered medicines with dose and timing, diet, exercise and
lifestyle, follow-up); the doctor's signature block and a footer with the clinic's contact details.
The clinic and doctor details are entered in the settings.

**The conversation is never printed.** The transcript and the audio are kept in the local database
for the doctor's records (and for later evaluation), but the patient only receives the prescription.

### 9b.4 Prescription draft with rules (`medquill/prescription/rules.py`)
The speech model writes no punctuation, so the transcript is split into sentences at the verbs that
end Urdu sentences (کریں، کروائیں، ہے، …). The rules then fill the sections:
- **Medicines and tests** are matched against the same term lists the speech model was trained on
  (generic and Pakistani brand names, tests), in English letters, in Urdu script (پیناڈول → Panadol)
  and as near-misspellings (thyroxn → Thyroxine, ایکرے → X-ray). Unnamed forms ("ایک cream") are kept.
- **Dose and timing** are read from the same sentence, including doses said as Urdu numbers
  ("چھ سو پچیس" → 625) and units written joined ("ملیگرام"), and Urdu instructions are translated
  ("دن میں دو بار" → twice a day, "کھانے کے بعد" → after meals, "پانچ دن تک" → for 5 days). When the
  doctor corrects a dose ("بیس ملی گرام، نہیں چالیس ملی گرام"), the corrected dose is used — but only
  when the correction clearly follows the same medicine, because a wrong dose is the worst possible
  error on a prescription.
- **Complaints** come from both speakers; **medicines, tests and advice only from the Doctor's lines**.
  A medicine the doctor rejects ("brufen مت لیں") is never prescribed, a medicine only the patient
  mentions is listed separately as "patient asked for (not added)", and a doctor's question is not
  advice.
- **Findings, diet, exercise and follow-up** are recognised from cue words and kept as the doctor's
  own Urdu sentence, so nothing is lost in translation. **Vitals** (e.g. "بی پی ایک سو پچاس بٹا نوے" →
  150/90) fill the vitals table.
The draft only reads the transcript and never changes it; the doctor confirms every item.

### 9b.5 Evaluation method (`medquill/evaluation/benchmark_rx.py`)
Test consultations were written with their correct prescriptions marked: four used while improving
the rules (tuning set), two real consultations recorded by the author, and **four held-out
consultations written afterwards and never used for tuning** (child with diarrhoea, hypertension
with a refused patient request, asthma, knee pain with a stopped self-medication). The transcripts
imitate the speech model's output (no punctuation, misspellings, medicine names in Urdu script).
For each method the benchmark reports precision, recall and F1 over all expected items, the share
of key details right (e.g. the corrected dose "Risek 40 mg"), whether a forbidden item appeared
(a medicine the doctor refused), the time per consultation and the memory used.

### 9b.6 Rules or a language model?
Real consultations first showed the original rules missing medicines in Urdu script or misspelled,
doses in Urdu numbers, and corrections. Two remedies were compared: improving the rules (§9b.4), and
small local language models (Qwen3.5, 0.8B / 2B / 4B parameters, 4-bit, run offline with llama.cpp,
forced to answer in a fixed JSON format with every item tied to a transcript line). Held-out results:

| Method | F1 | Precision | Recall | Time | Extra RAM / disk |
|---|---|---|---|---|---|
| First rules (tuning set) | 0.72 | 0.97 | 0.57 | instant | – |
| **Improved rules** | 0.79 | **0.88** | 0.72 | instant | – |
| Improved rules + Qwen3.5-2B writing the draft | 0.69 | 0.56 | 0.90 | 34 s after the consultation | 2.4 GB / 1.3 GB |
| Qwen3.5-4B writing the draft alone | 0.74 | 0.76 | 0.72 | 68 s | 3.7 GB / 2.5 GB |
| Improved rules + Qwen3.5-4B writing the draft | 0.85 | 0.77 | **0.95** | 69 s | 3.8 GB / 2.5 GB |
| Qwen3.5-0.8B writing alone (tuning set) | 0.21 | 0.21 | 0.20 | 50 s | 1.6 GB / 0.5 GB |
| **Improved rules + Qwen3.5-2B sentence labels (final)** | **0.84** | 0.81 | 0.87 | **1.0 s per sentence, during the consultation; ~0.1 s at the end** | 2.2 GB / 1.3 GB |
| Improved rules + Qwen3.5-4B sentence labels | 0.83 | 0.78 | 0.90 | 2.6 s per sentence | 3.3 GB / 2.5 GB |

**Findings.**
- Letting a small model *write* the prescription made it slow on a laptop CPU (the 4B reads ~25
  tokens/s and writes ~5 tokens/s, so ~70 s after each consultation) and let it invent text
  (diagnoses, findings, complaints that were never said).
- In the final design the model only **labels each of the doctor's own sentences** (finding, diet,
  lifestyle, follow-up, other). The prescription shows the doctor's sentence, so the model cannot
  invent text, and its answer is a few tokens per sentence. Each sentence is labelled while the
  consultation is still going on, so the draft is ready about 0.1 s after it ends.
- With this design the 2B model is as good as the 4B (F1 0.84 vs 0.83) at less than half the time and
  memory, so the 2B is used. The generic label "other advice" caused most wrong additions and is not
  used for the prescription.
- Medicines, doses, tests and complaints stay with the rules, which never prescribed a refused
  medicine in any test.
- AirLLM (streaming a model from disk layer by layer) was considered and rejected: it saves GPU memory
  at the cost of speed, the opposite of what a CPU laptop needs.
With only four held-out consultations the numbers are indicative; a larger set of real
consultations is future work.

### 9b.7 Tests in use
- **Streaming test:** the author's recordings streamed through the app's interface in 0.5 s chunks
  (as the browser does) gave the same transcripts as the command-line tool, labelled the author as
  Doctor (similarity 0.90–0.94) and a FLEURS speaker as Patient.
- **Live test consultations** read aloud by the author: a back-pain consultation (Panadol, a cream,
  Thyroxine once a day, X-ray, daily walk, follow-up, specialist referral all found) and a
  hypertension script (complaints, diagnosis, B.P 150/90, Panadol 500 three times a day for 5 days,
  Concor 5 mg daily in the morning, CBC, ECG, diet, exercise and follow-up found; the refused Brufen
  correctly left out). The one miss was **Risek**, which the speech model transcribed as "رئضک":
  too far from the real name to match safely, so it is left for the doctor — and for the next speech
  training round, which adds more brand names.
- A safety bug found in this test (the unrecognised Risek's corrected dose "40 mg" was attached to
  the previous medicine) was fixed and is covered by the rule that a correction must follow the same
  medicine.

## 10. Limitations and ethics

- The own-voice test sets come from one speaker (the author); other voices and accents are not yet tested.
- Synthetic speech comes from one voice per language; pitch shifting adds only limited variety.
- Models trained with MMS TTS speech inherit its **non-commercial** licence.
- Doctor/patient labels are tested only with the author's voice as the doctor and simulated
  conversations; overlapping speech and two people at very different distances from one microphone
  will cause more errors. The doctor must always review the final prescription.
- A voiceprint is personal (biometric) data: it stays on the laptop and is never uploaded or published.
- No patient data is used; the system runs fully offline so that real clinical audio would never leave the device.
- The prescription is only a **draft**: rules and the language model can miss or misplace items, and a
  speech error in a medicine name (e.g. Risek → "رئضک") cannot be recovered safely. The doctor reviews,
  corrects and confirms every prescription and remains responsible for it.
- The prescription evaluation uses few consultations (4 held-out, 2 real); results are indicative.
- The language model runs on the laptop CPU and needs ~2.2 GB of RAM; on a very weak laptop the app
  can run with the rules alone (F1 0.79, no extra memory).
- Patient records and consultation audio are personal data: they are stored only in the local
  database on the doctor's laptop, and the conversation is never printed for the patient.

## 11. Timeline

| Date (2026) | Milestone |
|---|---|
| 26 Sep | Baseline pipeline: stock Omnilingual + rule-based Hindi→Urdu conversion |
| 8 Oct | Whisper turbo LoRA experiment (128 clips); rejected for size |
| 10 Oct | Switched to Omnilingual fine-tuning; Round 1 (500 clips) and Round 2 (2,000 clips) on Kaggle |
| 11 Oct | Code published on GitHub; release v1.0 (round 2 model) |
| 11–12 Oct | Round 3: 8,000 real clips + 2,500 synthetic medical sentences |
| 13 Oct | Own-voice evaluation; Round 4 prepared; PDF progress report |
| 19 Oct | Round 4 trained on Kaggle (264 terms, two voices, real English medical speech); installed as the current model |
| 19 Oct | Doctor/Patient labels by voice (`medquill/asr/speakers.py`, TitaNet-Small), 93% in simulated consultations |
| 21 Oct | Web application (Next.js + SQLite): live consultation, review, history, settings, voice registration |
| 22 Oct | Usability revision; patient records; hospital-style A4 prescription slip; prescription sections (complaints → follow-up); rule improvements (Urdu-script names, Urdu-number doses, corrections); prescription benchmark; local language models compared (Qwen3.5 0.8B/2B/4B) |
| 23 Oct | Final design: the 2B model labels the doctor's sentences during the consultation (F1 0.84, draft ready ~0.1 s after the consultation) |
| 23 Oct | Real-speech plan: Gemini 3.8 Flash chosen as labelling teacher (WER 17.1% vs 35.8% for the project's model) |
| 25 Oct | YouTube dataset tool; Pakistani doctor channels found and checked; labels made consistent (English words in English letters); Whisper, Deepgram, Gemma 4 and YouTube captions tested as alternative teachers and rejected |
| 26 Oct | 122 channels, 3 h each; Indian channels removed; promotion/ad/intro filters; doctor–patient conversation finder (two-voice check); 190 h downloaded, labelling at 250 clips per request |
| 26 Oct (evening) | All 8,311 Urdu-script label words reviewed: 3,227 English spellings (1,374 labels corrected), context rules for ambiguous words, Punjabi clips kept; agreement check of every label against the project's model started |
| 27 Oct | 1,191 Pakistani medicine/lab-test videos (92 h) found and queued; synthetic term lists expanded to 264 brands and 104 lab tests (729 terms); downloads made robust to YouTube rate limits and internet outages |
| 28 Oct | Labelling made robust to Gemini overload and content-filter refusals; one-command scripts for the team (progress page, app, labelling); all 141 remaining review clips decided (100 Gemini/model disagreements and length mismatches excluded) |
| 31 Oct | Labelling reached 50 h; Round 5 training started on Kaggle (continues from Round 4; adds 47.8 h of real Pakistani doctors' speech from YouTube, 264 Pakistani medicine brands and 104 lab tests; 2 epochs) |
| 2 Nov | Round 6 (6 epochs) finished; installed as the current model (accuracy 79.6%) |
| 12–17 Nov | Round 8: all labelled YouTube data (≈145,000 clips), 6 epochs spread over 6 Kaggle runs on two accounts; each run continues from the previous one with one learning-rate plan |
| 17 Nov | Round 8 complete (V15): accuracy 82.9% (Round 6: 79.6%); FLEURS 28.2%, own voice 5.8% / 4.5%, code-switched 29.9% WER; faster on CPU; YouTube held-out 10.4% WER (Round 6: 14.7%). Installed as the current model |
| 20–21 Nov | New YouTube searches: 505 medicine / test / illness / symptom searches added 759 videos (62.6 h of new speech); 28 consultation searches, 7 user-approved two-voice videos (Urdu psychiatry OSCE role plays, live PTV doctor calls, physiotherapy session; 1.6 h). Dataset: 640 h train audio, ~25,000 new clips waiting for labels |
| 30 Nov | Gemini 3.8 Flash overloaded on the free tier since 21 Nov; other free Gemini models tested on the 30 code-switched clips: Flash-Lite models rejected (54–66% WER, Urdu in Roman letters); **Gemini 3 Flash (preview) WER 13.0%, CER 11.5%, English kept 91.3%** (3.8 Flash: 17.1 / 12.0 / 83.2) became the labelling teacher. Its labels are kept separate and rechecked by hand before training (keyboard-only review page). 45 h labelled in one afternoon; 38 h remain |

## 12. Future work

- Round 5 continues from the saved Round 4 full model (no need to start from the base model again).
- Round 5 adds the YouTube real-speech dataset (≈340 h of Pakistani doctors, Gemini labels, cleaned).
- A hand-corrected test set (300–500 clips of the held-out doctors and the doctor–patient conversations) to turn
  the YouTube data into a public benchmark for Urdu–English medical speech; published as video IDs, timestamps
  and corrected transcripts (the audio itself cannot be redistributed).
- Role-played doctor–patient consultations recorded by the team with the application (real conversations
  are rare on YouTube).
- Volunteer recordings from several speakers for a fairer test set (and later training).
- Add formal Urdu (news, prose) clips to recover FLEURS accuracy.
- Evaluate the prescription draft on more real consultations with two speakers (how many items the
  doctor has to add or remove).
- Fine-tune a small model (0.8B–2B) specifically for labelling or extracting prescriptions from
  Urdu–English transcripts, trained on synthetic consultations with exact labels generated from the
  medical term lists — expected to be faster and more accurate than the general model.
- Round 5 of speech training with more Pakistani brand names, so names such as Risek are transcribed
  correctly.
- A mobile client (phone as microphone) using the same speech-server interface.
- Test Doctor/Patient labels on real two-person recordings (volunteers).

## 13. Reproducibility

```bash
git clone https://github.com/danyala014-ops/urdu-medical-asr.git && cd urdu-medical-asr
pip install -r requirements.txt
# model: download omni-urdu-ft.zip from the GitHub Releases page and unzip into the repository
python -m medquill.app.live_transcribe --model omni-ft
python -m medquill.evaluation.benchmark eval_sets/urduspeech_codeswitched --models omni-urdu,omni-ft
```

Application (two terminals):

```bash
python -m medquill.app.server --llm        # speech server + local language model (needs models/llm/, see web/README.md)
cd web && npm install && npm run dev   # then open http://localhost:3000
python -m medquill.evaluation.benchmark_rx --cases eval_sets/rx_cases_heldout.json rules labels:models/llm/Qwen3.5-2B-Q4_K_M.gguf
```

Training: paste `medquill/training/train_omni_kaggle.py` into a Kaggle notebook (GPU T4, Internet on, dataset input
attached) and start it with **Save Version → Save & Run All**.

## 14. References

- Omnilingual ASR Team (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages.* Meta AI. https://huggingface.co/facebook/omniASR-CTC-300M
- Haq, A. N. et al. (2026). *UrduSpeech: A 156-Hour Urdu Speech Corpus with 12-Dimension Paralinguistic Annotations.* arXiv:2605.17846.
- Conneau, A. et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* https://huggingface.co/datasets/google/fleurs
- Pratap, V. et al. (2023). *Scaling Speech Technology to 1,000+ Languages* (MMS). https://huggingface.co/facebook/mms-tts-urd-script_arabic
- Koluguri, N. R., Park, T., Ginsburg, B. (2022). *TitaNet: Neural Model for Speaker Representation with 1D Depth-wise Separable Convolutions and Global Context.* ICASSP 2022. Model: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small
- Silero Team (2024). *Silero VAD: pre-trained enterprise-grade Voice Activity Detector.* https://github.com/snakers4/silero-vad
- Qwen Team (2026). *Qwen3.5* language models (0.8B–9B). https://huggingface.co/Qwen
- Gerganov, G. et al. *llama.cpp: LLM inference in C/C++.* https://github.com/ggml-org/llama.cpp
- Vercel. *Next.js* (version 16). https://nextjs.org
- Figure Eight. *Medical Speech, Transcription, and Intent.* https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent

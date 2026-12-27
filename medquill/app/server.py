"""Local speech server for the web app (web/): the fine-tuned model behind a small HTTP API.

Runs on this laptop only (127.0.0.1), fully offline once the models are downloaded. The Next.js
app forwards the browser's microphone audio here and stores sessions in its own SQLite database.

    python -m medquill.app.server               # model omni-ft on http://127.0.0.1:8765
    python -m medquill.app.server --port 9000 --model omni-ft-round3
    python -m medquill.app.server --llm         # + a local LLM (models/llm/) that labels the doctor's sentences
    python -m medquill.app.server --llm-write   # + a local LLM that writes its own draft (slow; for comparison)
API (audio = raw little-endian float32, 16 kHz mono, in the request body):
    GET  /health                 model name, whether the doctor's voice is registered
    POST /stream/start           {"labels": true} -> {"id": ...}   (one per consultation)
    POST /stream/<id>/audio      audio chunk -> {"utterances": [...], "speaking": bool}
    POST /stream/<id>/flush      finish the utterance in progress (pause / end) -> {"utterances": [...]}
    POST /stream/<id>/end        flush and forget the stream
    POST /register               >= 10 s of the doctor reading -> saves voices/doctor.npy
    POST /extract                {"lines": [{"role", "text"}], "mode": "fast"|"full"} -> draft prescription.
                                 fast: keyword rules (medquill/prescription/rules.py, instant; the live panel).
                                 full: rules + the local LLM (labels, or llm_extract.combine; when a
                                 consultation ends), or the rules alone if no LLM is installed or it fails.

Utterances are found with Silero VAD exactly like medquill/app/live_transcribe.py: an utterance ends after
1 s of silence (or is cut at a quiet point after 15 s), then it is transcribed and labelled
Doctor / Patient / "?" with medquill/asr/speakers.py.
"""

import json
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from silero_vad import load_silero_vad

import medquill.prescription.llm as llm_extract
import medquill.prescription.rules as prescription
import medquill.asr.speakers as speakers
from medquill.asr.engine import SAMPLE_RATE, load_asr
from medquill.app.live_transcribe import (END_SILENCE_MS, FRAME, FRAME_MS, MAX_UTTERANCE_S, PRE_ROLL_MS, SILENCE_PROB,
                             SPEECH_PROB, SPLIT_SEARCH_S)

MAX_BODY = 50 * 1024 * 1024
STREAM_IDLE_S = 30 * 60  # streams nobody has sent audio to for this long are dropped

asr = None
asr_lock = threading.Lock()   # one transcription at a time: the model already uses all cores
voiceprints = None            # speakers.VoiceprintModel, loaded on first use
labeler = None                # speakers.SpeakerLabeler for the registered doctor
streams = {}
streams_lock = threading.Lock()

# Optional local LLM for the prescription draft (off by default). In medquill/evaluation/benchmark_rx.py (2026-10-22)
# the improved keyword rules beat rules + Qwen3.5-2B on held-out consultations (F1 0.79 vs 0.69:
# the model finds more but invents about half of what it adds) and are instant with no download.
# --llm uses the first of these found in models/llm/, --llm <file.gguf> a given model.
# Most accurate first: rules + Qwen3.5-4B scored F1 0.85 (recall 0.95) on held-out consultations,
# ~70 s and 3.8 GB RAM per draft; rules + Qwen3.5-2B 0.69.
# Sentence labels (the default way, see LLM_MODE), held-out consultations: rules + Qwen3.5-2B labels
# F1 0.84 at ~1 s per sentence and 2.2 GB RAM; rules + Qwen3.5-4B labels 0.83 at ~2.6 s, 3.3 GB;
# rules alone 0.79. So the 2B comes first.
LLM_CANDIDATES = ["Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-4B-IQ4_XS.gguf"]
# How the LLM helps (2026-10-23): "labels" = it only labels the doctor's own sentences (diet,
# follow-up, ...), during the consultation, so the draft is ready seconds after it ends and no text
# is invented; "write" (--llm-write) = it writes its own draft after the consultation (slow).
LLM_MODE = "labels"
llm_path = None
llm = None
llm_lock = threading.Lock()
extract_lock = threading.Lock()


def get_llm():
    """Started on first use (a few seconds) and kept running."""
    global llm
    with llm_lock:
        if llm is None and llm_path:
            llm = llm_extract.LocalLLM(llm_path)
        return llm


label_queue = queue.Queue()


def label_worker():
    """Labels the doctor's sentences in the background while the consultation goes on."""
    while True:
        sentences, context = label_queue.get()
        try:
            llm_extract.label_sentences(sentences, get_llm(), context=context)
        except Exception as e:
            print(f"labelling failed (the end of the consultation will try again): {e!r}", file=sys.stderr, flush=True)


def full_extract(lines):
    if llm_path:
        try:
            model = get_llm()
            rules = prescription.extract(lines)
            if LLM_MODE == "labels":
                sentences = prescription.doctor_sentences(lines)
                labels = llm_extract.label_sentences(sentences, model)  # mostly done already: cached
                out = llm_extract.add_labelled(rules, list(zip(sentences, labels)))
                return {**out, "method": f"rules + {model.name} sentence labels"}
            with extract_lock:  # one at a time: it uses all CPU cores
                out = llm_extract.combine(rules, llm_extract.extract(lines, model))
            return {**out, "method": f"rules + {model.name}"}
        except Exception as e:
            print(f"LLM extraction failed, using the rules: {e!r}", file=sys.stderr, flush=True)
    return {**prescription.extract(lines), "method": "rules"}


def get_labeler():
    global voiceprints, labeler
    if labeler is None and speakers.is_registered():
        voiceprints = voiceprints or speakers.VoiceprintModel()
        labeler = speakers.SpeakerLabeler(model=voiceprints)
    return labeler


class Stream:
    """VAD state machine of medquill/app/live_transcribe.py, fed with chunks instead of a microphone loop."""

    def __init__(self, labels):
        self.vad = load_silero_vad()
        self.labels = labels
        self.lock = threading.Lock()
        self.pre_roll = deque(maxlen=int(PRE_ROLL_MS / FRAME_MS))
        self.leftover = np.zeros(0, np.float32)
        self.utterance, self.probs = [], []
        self.speaking, self.silence_ms = False, 0.0
        self.samples = 0          # samples seen so far (for start/end times)
        self.utt_start = 0
        self.last_seen = time.time()
        self.last_doctor_sentence = ""

    def _finalize(self, frames):
        audio = np.concatenate(frames)
        start = self.utt_start
        self.utt_start += len(audio)
        with asr_lock:
            text = asr.transcribe(audio)
        if not text:
            return None
        role, score = None, None
        if self.labels and (lab := get_labeler()):
            role, score = lab.label(audio)
        if llm_path and LLM_MODE == "labels" and role in ("Doctor", None):
            sentences = prescription._sentences(" ".join(text.split()))
            if sentences:
                label_queue.put((sentences, self.last_doctor_sentence))
                self.last_doctor_sentence = sentences[-1]
        return {"text": text, "role": role, "score": None if score is None else round(score, 3),
                "terms": prescription.terms(text),
                "start_s": round(start / SAMPLE_RATE, 2), "end_s": round((start + len(audio)) / SAMPLE_RATE, 2)}

    def feed(self, audio):
        out = []
        self.last_seen = time.time()
        audio = np.concatenate([self.leftover, audio])
        n = len(audio) // FRAME * FRAME
        self.leftover = audio[n:]
        for i in range(0, n, FRAME):
            frame = audio[i:i + FRAME]
            self.samples += FRAME
            prob = self.vad(torch.from_numpy(frame), SAMPLE_RATE).item()
            self.pre_roll.append(frame)
            if not self.speaking:
                if prob >= SPEECH_PROB:
                    self.speaking, self.utterance = True, list(self.pre_roll)
                    self.probs = [1.0] * len(self.utterance)
                    self.utt_start = self.samples - len(self.utterance) * FRAME
                    self.silence_ms = 0.0
                continue
            self.utterance.append(frame)
            self.probs.append(prob)
            self.silence_ms = self.silence_ms + FRAME_MS if prob < SILENCE_PROB else 0.0
            if self.silence_ms >= END_SILENCE_MS:
                out.append(self._finalize(self.utterance))
                self.speaking, self.utterance, self.probs = False, [], []
            elif len(self.utterance) * FRAME / SAMPLE_RATE >= MAX_UTTERANCE_S:
                search = int(SPLIT_SEARCH_S * SAMPLE_RATE / FRAME)
                smooth = np.convolve(self.probs[-search:], np.ones(7) / 7, mode="same")
                cut = len(self.probs) - search + int(np.argmin(smooth[3:-3])) + 3
                out.append(self._finalize(self.utterance[:cut]))
                self.utterance, self.probs = self.utterance[cut:], self.probs[cut:]
        return [u for u in out if u]

    def flush(self):
        out = []
        if self.speaking and self.utterance:
            out.append(self._finalize(self.utterance))
        self.speaking, self.utterance, self.probs, self.silence_ms = False, [], [], 0.0
        self.vad.reset_states()
        return [u for u in out if u]


def register_doctor(audio):
    global voiceprints, labeler
    speech = speakers.speech_only(audio)
    got = len(speech) / SAMPLE_RATE
    if got < 10:
        raise ValueError(f"Only {got:.0f} s of speech was heard; at least 10 s is needed (30 s is better).")
    voiceprints = voiceprints or speakers.VoiceprintModel()
    speakers.DOCTOR_PRINT.parent.mkdir(exist_ok=True)
    np.save(speakers.DOCTOR_PRINT, voiceprints.voiceprint(speech))
    labeler = None  # reload with the new voiceprint
    return got


def drop_idle_streams():
    while True:
        time.sleep(60)
        with streams_lock:
            for sid in [s for s, st in streams.items() if time.time() - st.last_seen > STREAM_IDLE_S]:
                streams.pop(sid)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet: one line per request is too noisy for 2 req/s
        pass

    def _send(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        return self.rfile.read(n) if n else b""

    def _audio(self):
        raw = self._body()
        return np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4").astype(np.float32)

    def _stream(self, sid):
        with streams_lock:
            return streams.get(sid)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "model": MODEL_NAME, "llm": Path(llm_path).stem if llm_path else None,
                                    "doctor_registered": speakers.is_registered(),
                                    "enroll_text": speakers.ENROLL_TEXT,
                                    "enroll_seconds": speakers.ENROLL_SPEECH_S,
                                    "streams": len(streams)})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            parts = self.path.strip("/").split("/")
            if parts == ["stream", "start"]:
                opts = json.loads(self._body() or b"{}")
                sid = uuid.uuid4().hex
                with streams_lock:
                    streams[sid] = Stream(labels=bool(opts.get("labels", True)))
                return self._send(200, {"id": sid, "labels": bool(opts.get("labels", True)) and speakers.is_registered()})
            if len(parts) == 3 and parts[0] == "stream":
                stream = self._stream(parts[1])
                if not stream:
                    return self._send(404, {"error": "unknown stream (the speech server may have restarted)"})
                with stream.lock:  # chunks of one stream are processed in order
                    if parts[2] == "audio":
                        return self._send(200, {"utterances": stream.feed(self._audio()), "speaking": stream.speaking})
                    if parts[2] in ("flush", "end"):
                        self._body()
                        out = stream.flush()
                        if parts[2] == "end":
                            with streams_lock:
                                streams.pop(parts[1], None)
                        return self._send(200, {"utterances": out, "speaking": False})
            if parts == ["register"]:
                got = register_doctor(self._audio())
                return self._send(200, {"ok": True, "speech_s": round(got, 1)})
            if parts == ["extract"]:
                body = json.loads(self._body() or b"{}")
                lines = body.get("lines", [])
                if body.get("mode") == "full":
                    return self._send(200, full_extract(lines))
                return self._send(200, {**prescription.extract(lines), "method": "rules"})
            self._send(404, {"error": "not found"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # keep serving; report the problem to the app
            print(f"error on {self.path}: {e!r}", file=sys.stderr, flush=True)
            self._send(500, {"error": str(e)})


def main():
    global asr, MODEL_NAME
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1]) if "--port" in args else 8765
    MODEL_NAME = args[args.index("--model") + 1] if "--model" in args else "omni-ft"
    global llm_path, LLM_MODE
    if "--llm-write" in args:
        LLM_MODE = "write"
        args = [("--llm" if a == "--llm-write" else a) for a in args]
    if "--llm" in args:
        i = args.index("--llm") + 1
        llm_path = args[i] if i < len(args) and args[i].endswith(".gguf") else next(
            (str(llm_extract.LLM_DIR / f) for f in LLM_CANDIDATES if (llm_extract.LLM_DIR / f).exists()), None)
    how = (f"rules + local LLM {Path(llm_path).name} ({'labels the doctor’s sentences' if LLM_MODE == 'labels' else 'writes a draft'})"
           if llm_path else "keyword rules")
    print(f"prescription draft: {how}", flush=True)
    print(f"loading {MODEL_NAME} (int8 ONNX, CPU)...", flush=True)
    asr = load_asr(MODEL_NAME)
    if speakers.is_registered():
        print("loading speaker model (Doctor/Patient labels)...", flush=True)
        get_labeler()
    threading.Thread(target=drop_idle_streams, daemon=True).start()
    if llm_path:  # load it now, so the first consultation doesn't wait for it
        # Started here, in the main thread: the model server is then tied to this program and stops
        # with it (a model server started from a request thread would stop when that thread ends).
        print(f"loading {Path(llm_path).name} for prescription drafts...", flush=True)
        try:
            get_llm()
        except Exception as e:
            print(f"could not start the LLM, using the rules: {e}", file=sys.stderr, flush=True)
            llm_path = None
    if llm_path and LLM_MODE == "labels":
        threading.Thread(target=label_worker, daemon=True).start()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        sys.exit(f"port {port} is already in use: the speech server is probably already running "
                 f"(check http://127.0.0.1:{port}/health), or start this one with --port <another>")
    print(f"speech server ready on http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if llm:
            llm.close()


MODEL_NAME = "omni-ft"

if __name__ == "__main__":
    main()

"""Who is speaking: the doctor or the patient?

The doctor registers their voice once (reads a short passage, ~30 s of speech). The app stores a
"voiceprint" (a 192-number speaker embedding from NVIDIA TitaNet-Small, 39 MB ONNX, CPU) in
voices/doctor.npy. During a consultation every utterance from medquill/app/live_transcribe.py gets its own
voiceprint and is labelled Doctor or Patient by how similar it is to the doctor's.
Very short utterances (< MIN_UTTERANCE_S) are labelled "?": too little audio to tell.

The threshold errs on the safe side: an unclear utterance becomes Patient, so a patient's request
("augmentin de dein") is not mistaken for the doctor's prescription; at worst a doctor's line is
missed and the doctor adds it when reviewing. (Adapting the voiceprints during a consultation was
tried and gave the same accuracy but some Patient->Doctor errors, so it was dropped.)

Usage:
    python -m medquill.asr.speakers                    # register the doctor's voice with the microphone
    python -m medquill.asr.speakers --device 2         # ...using microphone #2
    python -m medquill.asr.speakers --file doctor.wav  # register from a recording instead
    python -m medquill.asr.speakers --check clip.wav   # print Doctor/Patient + similarity score for a recording
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np

from medquill.paths import MODELS, VOICES

SAMPLE_RATE = 16000
MODEL_PATH = MODELS / "speaker" / "nemo_en_titanet_small.onnx"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speaker-recongition-models/nemo_en_titanet_small.onnx")
DOCTOR_PRINT = VOICES / "doctor.npy"   # private (git-ignored): a voiceprint is personal data

ENROLL_SPEECH_S = 30      # seconds of speech needed to register
MIN_UTTERANCE_S = 1.0     # shorter utterances are labelled "?"
# Cosine similarity to the doctor's voiceprint at or above which an utterance is the doctor's.
# Measured on the author's voice vs 60 other speakers (FLEURS + UrduSpeech): other speakers 0.19
# on average (max 0.40), the author 0.36-0.84; 93% of utterances right in simulated consultations.
DOCTOR_THRESHOLD = 0.40

ENROLL_TEXT = """\
السلام علیکم، میں ڈاکٹر ہوں اور یہ میری آواز کی رجسٹریشن ہے۔
آپ کو کب سے fever اور cough ہے؟ کیا سانس لینے میں تکلیف ہوتی ہے؟
میں آپ کا blood pressure اور oxygen saturation چیک کرتا ہوں۔
آپ paracetamol دن میں تین بار کھانے کے بعد لیں، اور CBC test کروائیں۔
اگر chest pain ہو یا بخار تین دن میں کم نہ ہو تو فوراً دوبارہ آئیں۔
Please take the medicine on time and drink plenty of water.
"""


def _download_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading speaker model (39 MB) to {MODEL_PATH} ...", flush=True)
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.rename(MODEL_PATH)


class VoiceprintModel:
    def __init__(self, num_threads=2):
        import sherpa_onnx

        if not MODEL_PATH.exists():
            _download_model()
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODEL_PATH), num_threads=num_threads)
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def voiceprint(self, audio):
        """Unit-length speaker embedding of 16 kHz mono float32 audio."""
        stream = self.extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(audio, dtype=np.float32))
        stream.input_finished()
        emb = np.array(self.extractor.compute(stream), dtype=np.float32)
        return emb / np.linalg.norm(emb)


class SpeakerLabeler:
    """Labels utterances as "Doctor", "Patient" or "?"."""

    def __init__(self, model=None, doctor_print=None):
        self.model = model or VoiceprintModel()
        doctor = np.load(DOCTOR_PRINT) if doctor_print is None else doctor_print
        self.doctor = doctor / np.linalg.norm(doctor)

    def label(self, audio):
        """Returns (role, similarity to the doctor; None for "?")."""
        if len(audio) < MIN_UTTERANCE_S * SAMPLE_RATE:
            return "?", None
        score = float(self.model.voiceprint(audio) @ self.doctor)
        return ("Doctor" if score >= DOCTOR_THRESHOLD else "Patient"), score


def is_registered():
    return DOCTOR_PRINT.exists()


def speech_only(audio):
    """Drop silences (Silero VAD) so pauses don't dilute the voiceprint."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    stamps = get_speech_timestamps(torch.from_numpy(audio), load_silero_vad(), sampling_rate=SAMPLE_RATE)
    return np.concatenate([audio[s["start"]:s["end"]] for s in stamps]) if stamps else audio[:0]


def record_speech(device, seconds):
    """Record from the mic until `seconds` of speech were heard (Ctrl+C to stop early)."""
    import sounddevice as sd
    import torch
    from silero_vad import load_silero_vad

    vad, frame = load_silero_vad(), 512
    chunks, speech_frames, need = [], 0, int(seconds * SAMPLE_RATE / frame)
    with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=frame) as mic:
        try:
            while speech_frames < need:
                data = mic.read(frame)[0][:, 0].copy()
                chunks.append(data)
                if vad(torch.from_numpy(data), SAMPLE_RATE).item() >= 0.5:
                    speech_frames += 1
                    sys.stdout.write(f"\r  speech recorded: {speech_frames * frame / SAMPLE_RATE:4.1f} / {seconds} s")
                    sys.stdout.flush()
        except KeyboardInterrupt:
            pass
    print()
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def register(audio):
    speech = speech_only(audio)
    got = len(speech) / SAMPLE_RATE
    if got < 10:
        sys.exit(f"only {got:.0f} s of speech heard; need at least 10 s (30 s is better). Nothing saved.")
    DOCTOR_PRINT.parent.mkdir(exist_ok=True)
    np.save(DOCTOR_PRINT, VoiceprintModel().voiceprint(speech))
    print(f"doctor's voice registered from {got:.0f} s of speech -> {DOCTOR_PRINT}")
    print("live_transcribe.py will now label every line as Doctor or Patient.")


def main():
    import librosa

    args = sys.argv[1:]
    if "--check" in args:
        path = args[args.index("--check") + 1]
        if not is_registered():
            sys.exit("no doctor voice registered yet: run  python -m medquill.asr.speakers")
        audio = speech_only(librosa.load(path, sr=SAMPLE_RATE, mono=True)[0])
        role, score = SpeakerLabeler().label(audio)
        print(f"{role}  (similarity to doctor: {'n/a' if score is None else f'{score:.2f}'})")
        return

    if "--file" in args:
        register(librosa.load(args[args.index("--file") + 1], sr=SAMPLE_RATE, mono=True)[0])
        return

    from medquill.asr.microphones import choose_device

    requested = args[args.index("--device") + 1] if "--device" in args else None
    device, device_name = choose_device(SAMPLE_RATE, requested)
    if is_registered():
        print("(a doctor voice is already registered; it will be replaced)")
    print(f"\nRegister the doctor's voice on {device_name}.")
    print("Sit where you will sit during consultations and read this aloud at a normal pace")
    print("(repeat it if needed; recording stops by itself after 30 s of speech):\n")
    print(ENROLL_TEXT)
    input("Press Enter to start recording...")
    register(record_speech(device, ENROLL_SPEECH_S))


if __name__ == "__main__":
    main()

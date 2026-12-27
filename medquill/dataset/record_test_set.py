"""Record a test set: read sentences aloud one by one; saves <nn>.wav + <nn>.txt for medquill/evaluation/benchmark.py.

Usage:
    python -m medquill.dataset.record_test_set ali                        # eval_sets/pakistan_rx_ali/, sentences from
                                                         # eval_sets/pakistan_rx_sentences.txt
    python -m medquill.dataset.record_test_set ali --device 2             # use microphone #2
    python -m medquill.dataset.record_test_set ali --sentences my.txt     # other sentences (one per line)

For each sentence: press Enter, read it at a normal pace; recording stops by itself after a
short pause. Then Enter keeps it, r records it again, s skips it. Already recorded sentences are
skipped, so you can stop with Ctrl+C and continue later. Then score the models with:
    python -m medquill.evaluation.benchmark eval_sets/pakistan_rx_ali --models omni-ft-round3,omni-ft
The recordings are personal data: these folders are not tracked by git.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from medquill.paths import ROOT, EVAL_SETS

SAMPLE_RATE = 16000
FRAME = 512                 # Silero VAD frame (32 ms)
END_SILENCE_S = 1.5         # pause that ends a recording
MAX_SECONDS = 30
DEFAULT_SENTENCES = EVAL_SETS / "pakistan_rx_sentences.txt"


def record_until_pause(device, vad):
    import sounddevice as sd
    import torch

    chunks, heard, silent = [], False, 0
    with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=FRAME) as mic:
        while len(chunks) * FRAME < MAX_SECONDS * SAMPLE_RATE:
            frame = mic.read(FRAME)[0][:, 0].copy()
            chunks.append(frame)
            speech = vad(torch.from_numpy(frame), SAMPLE_RATE).item() >= 0.5
            heard = heard or speech
            silent = 0 if speech else silent + 1
            if heard and silent * FRAME >= END_SILENCE_S * SAMPLE_RATE:
                break
    audio = np.concatenate(chunks)
    return audio if heard else None


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith("--"):
        sys.exit(__doc__)
    speaker = args[0]
    sentences_file = Path(args[args.index("--sentences") + 1]) if "--sentences" in args else DEFAULT_SENTENCES
    sentences = [s.strip() for s in sentences_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    out_dir = EVAL_SETS / f"pakistan_rx_{speaker}"
    out_dir.mkdir(parents=True, exist_ok=True)

    from silero_vad import load_silero_vad

    from medquill.asr.microphones import choose_device

    requested = args[args.index("--device") + 1] if "--device" in args else None
    device, device_name = choose_device(SAMPLE_RATE, requested)
    vad = load_silero_vad()
    print(f"\nRecording {len(sentences)} sentences on {device_name} into {out_dir}\n")

    try:
        for i, sentence in enumerate(sentences, 1):
            wav = out_dir / f"{i:02d}.wav"
            if wav.exists():
                continue
            while True:
                print(f"[{i}/{len(sentences)}]  {sentence}")
                input("   Enter = start recording ")
                print("   recording... (stops after a short pause)")
                audio = record_until_pause(device, vad)
                if audio is None:
                    print("   no speech heard, try again")
                    continue
                answer = input(f"   {len(audio) / SAMPLE_RATE:.1f} s. Enter = keep, r = again, s = skip: ").strip().lower()
                if answer == "r":
                    continue
                if answer != "s":
                    sf.write(wav, audio, SAMPLE_RATE)
                    wav.with_suffix(".txt").write_text(sentence + "\n", encoding="utf-8")
                print()
                break
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue where you left off")
        return
    print(f"done. Score it with:  python -m medquill.evaluation.benchmark {out_dir.relative_to(ROOT)} --models omni-ft-round3,omni-ft")


if __name__ == "__main__":
    main()

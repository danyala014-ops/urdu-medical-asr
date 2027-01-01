"use client";

import { BookOpen } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { duration } from "@/lib/format";
import { openMic, SAMPLE_RATE, savedMicId, type Mic } from "@/lib/mic";
import { LevelBars } from "./level-bars";
import { useAsrHealth } from "./nav";
import { Spinner } from "./submit-button";
import { btn, ButtonLink, Notice, Panel } from "./ui";

const MIN_S = 12; // the speech server needs at least 10 s of speech
const EXTRA_S = 5; // stop by itself a little after the target

export function RegisterVoice() {
  const router = useRouter();
  const health = useAsrHealth(30000);
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [levels, setLevels] = useState<number[]>([]);
  const [status, setStatus] = useState<{ kind: "error" | "ok" | "busy"; text: string } | null>(null);
  const mic = useRef<Mic | null>(null);
  const chunks = useRef<Float32Array[]>([]);
  const target = health?.enroll_seconds ?? 30;

  useEffect(() => () => void mic.current?.stop().catch(() => {}), []);

  // If the microphone is open but no sound arrives, say so instead of a timer stuck at 00:00.
  useEffect(() => {
    if (!recording || seconds > 0) return;
    const t = setTimeout(
      () =>
        setStatus({
          kind: "error",
          text: "No sound is reaching the page from the microphone. Press STOP, check the microphone in Settings, then press REC again.",
        }),
      3000,
    );
    return () => clearTimeout(t);
  }, [recording, seconds]);

  async function toggle() {
    if (recording) return stop();
    setStatus(null);
    chunks.current = [];
    setSeconds(0);
    try {
      let samples = 0;
      mic.current = await openMic({
        deviceId: savedMicId() || undefined,
        onAudio: (c) => {
          chunks.current.push(c);
          samples += c.length;
          setSeconds(samples / SAMPLE_RATE);
          setStatus((st) => (st?.kind === "error" ? null : st)); // sound arrived: clear a "no sound" warning
          if (samples / SAMPLE_RATE >= target + EXTRA_S) stop();
        },
        onLevel: (rms) => setLevels((l) => [...l.slice(-40), rms]),
      });
      setRecording(true);
    } catch (e) {
      const err = e as Error;
      setStatus({
        kind: "error",
        text:
          err.name === "NotAllowedError"
            ? "The browser blocked the microphone. Click the microphone icon in the address bar, choose Allow, and press REC again."
            : err.name === "NotFoundError"
              ? "No microphone was found. Plug one in and press REC again."
              : err.name === "NotReadableError"
                ? "The microphone is busy in another program (e.g. a call). Close it and press REC again."
                : err.message,
      });
    }
  }

  async function stop() {
    const m = mic.current;
    mic.current = null;
    await m?.stop();
    setRecording(false);
    setLevels([]);
  }

  async function save() {
    await stop();
    const all = new Float32Array(chunks.current.reduce((n, c) => n + c.length, 0));
    let o = 0;
    for (const c of chunks.current) {
      all.set(c, o);
      o += c.length;
    }
    setStatus({ kind: "busy", text: "Saving voiceprint…" });
    const res = await fetch("/api/asr/register", { method: "POST", body: all.buffer }).catch(() => null);
    if (!res) return setStatus({ kind: "error", text: "The app could not be reached. Check it is still running, then press Save voiceprint again." });
    const data = await res.json().catch(() => ({}));
    if (!res.ok)
      return setStatus({ kind: "error", text: `${data.error ?? "Could not save the voiceprint."} Press REC to record again.` });
    setStatus({ kind: "ok", text: `Voice registered from ${Math.round(data.speech_s)} s of speech.` });
    setTimeout(() => router.push("/settings"), 1200);
  }

  const progress = Math.min(1, seconds / target);
  const enough = seconds >= MIN_S;

  return (
    <div className="mx-auto max-w-lg space-y-5">
      <ol className="space-y-1 text-sm text-ink-2">
        <li>1. Sit where you sit during consultations.</li>
        <li>2. Press REC and read the passage aloud at your normal pace.</li>
        <li>3. Press Save voiceprint. It stays on this laptop.</li>
      </ol>

      <Panel title="Passage to read" icon={<BookOpen />}>
        {health?.enroll_text ? (
          <p dir="rtl" className="urdu whitespace-pre-line text-lg">
            {health.enroll_text}
          </p>
        ) : (
          <p className="text-sm text-ink-3">{health && !health.ok ? "The speech model is not running; start medquill/app/server.py first." : "Loading…"}</p>
        )}
      </Panel>

      <div className="flex flex-col items-center gap-3">
        <LevelBars levels={levels} active={recording} />
        <button
          onClick={toggle}
          disabled={status?.kind === "busy" || !health?.ok}
          aria-pressed={recording}
          className={`flex h-20 w-20 items-center justify-center rounded-full border-2 text-sm font-semibold transition-colors disabled:opacity-40 ${
            recording ? "border-rec bg-rec text-white" : "border-accent bg-surface text-accent hover:bg-accent-soft"
          }`}
        >
          {recording ? "STOP" : seconds ? "REDO" : "REC"}
        </button>
        <div className="w-full max-w-xs">
          <div className="relative h-2 overflow-hidden rounded-full bg-muted" role="progressbar" aria-valuenow={Math.round(seconds)} aria-valuemax={target}>
            <div className={`h-full transition-[width] ${enough ? "bg-ok" : "bg-accent"}`} style={{ width: `${progress * 100}%` }} />
            <div className="absolute inset-y-0 w-0.5 bg-ink-3" style={{ left: `${(MIN_S / target) * 100}%` }} aria-hidden />
          </div>
          <p className="mt-1.5 text-center text-xs tabular-nums text-ink-3">
            {duration(seconds)} of {duration(target)} ·{" "}
            {enough ? "enough to save; 30 s gives the best labels" : `at least ${MIN_S} s needed`}
          </p>
        </div>
      </div>

      {status && (
        <Notice tone={status.kind === "error" ? "error" : status.kind === "ok" ? "ok" : "info"} title={status.text} />
      )}

      <div className="flex flex-col gap-2">
        <button onClick={save} disabled={!enough || status?.kind === "busy" || !health?.ok} className={btn.primary}>
          {status?.kind === "busy" && <Spinner />}
          {status?.kind === "busy" ? "Saving…" : "Save voiceprint"}
        </button>
        <ButtonLink href="/settings" variant="ghost">
          Cancel
        </ButtonLink>
      </div>
    </div>
  );
}

"use client";

import { ScrollText, Sparkles } from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { duration, patientName } from "@/lib/format";
import { openMic, SAMPLE_RATE, savedMicId, type Mic } from "@/lib/mic";
import type { Extraction, Session, Utterance } from "@/lib/types";
import { LevelBars } from "./level-bars";
import { TranscriptLine } from "./transcript";
import { Spinner } from "./submit-button";
import { btn, FlowSteps, Notice, Panel, Pill } from "./ui";

type Phase = "idle" | "starting" | "recording" | "pausing" | "paused" | "ending" | "error";

async function post(url: string, body?: BodyInit) {
  const res = await fetch(url, { method: "POST", body });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error ?? `request failed (${res.status})`);
  return data;
}

export function LiveConsultation({
  session,
  initialUtterances,
  recordedS,
}: {
  session: Session;
  initialUtterances: Utterance[];
  recordedS: number;
}) {
  const router = useRouter();
  const [utterances, setUtterances] = useState(initialUtterances);
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [levels, setLevels] = useState<number[]>([]);
  const [elapsed, setElapsed] = useState(recordedS);
  const [speaking, setSpeaking] = useState(false);
  const [labels, setLabels] = useState(session.labels === 1);
  const [micLabel, setMicLabel] = useState("");
  const [detected, setDetected] = useState<Extraction | null>(null);

  const mic = useRef<Mic | null>(null);
  const streamId = useRef<string | null>(null);
  const queue = useRef<Float32Array[]>([]);
  const pumping = useRef<Promise<void> | null>(null);
  const failed = useRef(false);
  const autoStarted = useRef(false);
  const bottom = useRef<HTMLDivElement>(null);
  const base = `/api/sessions/${session.id}/stream`;

  const fail = useCallback((e: unknown) => {
    failed.current = true;
    setError((e as Error).message);
    setPhase("error");
    mic.current?.stop().catch(() => {});
    mic.current = null;
  }, []);

  const addUtterances = useCallback((list: Utterance[]) => {
    if (list.length) setUtterances((prev) => [...prev, ...list]);
  }, []);

  // Sends queued audio one request at a time (so the server sees it in order). A backlog is
  // merged into one request, so a slow transcription never makes the queue grow.
  const pump = useCallback(() => {
    if (pumping.current) return pumping.current;
    pumping.current = (async () => {
      while (queue.current.length && !failed.current && streamId.current) {
        const parts = queue.current.splice(0);
        const merged = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
        let o = 0;
        for (const p of parts) {
          merged.set(p, o);
          o += p.length;
        }
        try {
          const res = await post(`${base}/${streamId.current}/audio`, merged.buffer);
          addUtterances(res.utterances);
          setSpeaking(res.speaking);
        } catch (e) {
          fail(e);
        }
      }
      pumping.current = null;
    })();
    return pumping.current;
  }, [base, addUtterances, fail]);

  const start = useCallback(async () => {
    failed.current = false;
    queue.current = [];
    setError("");
    setPhase("starting");
    try {
      const stream = await post(base);
      streamId.current = stream.streamId;
      setLabels(stream.labels);
      setElapsed(stream.offset);
      let samples = 0;
      mic.current = await openMic({
        deviceId: savedMicId() || undefined,
        onAudio: (chunk) => {
          samples += chunk.length;
          setElapsed(stream.offset + samples / SAMPLE_RATE);
          queue.current.push(chunk);
          pump();
        },
        onLevel: (rms) => setLevels((l) => [...l.slice(-40), rms]),
      });
      setMicLabel(mic.current.label);
      setPhase("recording");
    } catch (e) {
      const err = e as Error;
      fail(
        err.name === "NotAllowedError"
          ? new Error("The browser blocked the microphone. Click the microphone icon in the address bar, choose Allow, then press Try again.")
          : err.name === "NotFoundError" || err.name === "OverconstrainedError"
            ? new Error("The chosen microphone was not found. Plug it in, or pick another one in Settings, then press Try again.")
            : err,
      );
    }
  }, [base, pump, fail]);

  /** Stop the microphone, send what is left and let the server finish the current line. */
  const stopAndFlush = useCallback(
    async (action: "flush" | "end") => {
      await mic.current?.stop();
      mic.current = null;
      await pump();
      if (streamId.current && !failed.current) {
        const res = await post(`${base}/${streamId.current}/${action}`);
        addUtterances(res.utterances);
      }
      if (action === "end") streamId.current = null;
      setSpeaking(false);
      setLevels([]);
    },
    [base, pump, addUtterances],
  );

  async function pause() {
    setPhase("pausing");
    try {
      await stopAndFlush("end"); // resume opens a fresh stream (survives a speech-server restart)
      setPhase("paused");
    } catch (e) {
      fail(e);
    }
  }

  async function end() {
    if (!utterances.length && !confirm("Nothing has been transcribed yet. End the consultation anyway?")) return;
    setPhase("ending");
    try {
      if (streamId.current) await stopAndFlush("end");
    } catch {
      // the lines already saved are kept; finish anyway
    }
    try {
      await post(`/api/sessions/${session.id}/end`);
      router.push(`/sessions/${session.id}/review`);
    } catch (e) {
      fail(e);
    }
  }

  // Start listening as soon as the page opens (once, also under React's dev double-mount);
  // stop the microphone when leaving the page.
  useEffect(() => {
    if (!autoStarted.current) {
      autoStarted.current = true;
      start();
    }
    return () => {
      mic.current?.stop().catch(() => {});
      if (streamId.current) navigator.sendBeacon(`${base}/${streamId.current}/end`);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (phase === "recording") e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [phase]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [utterances.length, speaking]);

  // "Detected so far": draft prescription from the lines so far (cheap; runs after each new line).
  useEffect(() => {
    if (!utterances.length) return;
    const t = setTimeout(() => {
      fetch("/api/asr/extract", {
        method: "POST",
        body: JSON.stringify({ lines: utterances.map((u) => ({ role: u.role, text: u.text })) }),
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((x) => x && setDetected(x));
    }, 300);
    return () => clearTimeout(t);
  }, [utterances]);

  const recording = phase === "recording";
  const busy = phase === "starting" || phase === "pausing" || phase === "ending";
  const complaints = [...(detected?.complaints ?? []), ...(detected?.diagnoses ?? [])].map((s) => s.name);
  const medicines = detected?.medicines?.map((m) => [m.name, m.detail.split(" · ")[0]].filter(Boolean).join(" ")) ?? [];
  const tests = detected?.tests?.map((t) => t.name) ?? [];
  const instructions = [detected?.diet, detected?.lifestyle, detected?.followup, detected?.findings].reduce((n, l) => n + (l?.length ?? 0), 0);

  return (
    <div className="flex flex-col gap-3 md:h-[calc(100dvh-4rem)]">
      <div className="shrink-0">
        <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <h1 className="text-xl font-semibold tracking-tight md:text-2xl">{patientName(session.patient)}</h1>
          <FlowSteps current={0} className="order-last w-full md:order-none md:mr-auto md:w-auto" />
          <span
            className="inline-flex items-center gap-2 rounded-full bg-ink px-3 py-1.5 text-sm tabular-nums text-white"
            aria-live="polite"
          >
            <span className={`h-2 w-2 rounded-full ${recording ? "animate-pulse bg-red-400" : "bg-white/50"}`} />
            {STATE_TEXT[phase]} · {duration(elapsed)}
          </span>
        </header>
      </div>

      {error && (
        <Notice
          tone="error"
          title="Recording stopped. Everything transcribed so far is saved."
          action={
            phase === "error" && (
              <button onClick={start} className={btn.primary}>
                Try again
              </button>
            )
          }
        >
          {error}
        </Notice>
      )}

      <div className="grid gap-3 md:min-h-0 md:flex-1 md:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        {/* the transcript scrolls inside its box, so the page itself never needs scrolling */}
        <Panel title="Live transcript" icon={<ScrollText />} className="flex min-h-[50vh] flex-col md:min-h-0">
          <div className="max-h-[62vh] min-h-0 flex-1 space-y-3 overflow-y-auto pr-1 md:max-h-none">
            {utterances.length === 0 && !speaking && (
              <p className="py-12 text-center text-sm text-ink-3">
                {recording
                  ? "Listening… each line appears about a second after the speaker pauses."
                  : phase === "starting"
                    ? "Starting the microphone…"
                    : "Not recording."}
              </p>
            )}
            {utterances.map((u) => (
              <TranscriptLine key={u.id} u={u} />
            ))}
            {speaking && (
              <div className="flex items-center gap-2 rounded-xl border border-dashed border-line p-3 text-sm text-ink-3">
                <Spinner /> Hearing speech…
              </div>
            )}
            <div ref={bottom} />
          </div>
        </Panel>

        <div className="flex flex-col gap-3 md:min-h-0">
          <section className="shrink-0 rounded-xl border border-line bg-surface px-4 py-2" aria-label="Microphone">
            <LevelBars levels={levels} active={recording} className="h-9" />
            <p className="truncate text-center text-xs text-ink-3" title={micLabel}>
              {micLabel || "Microphone"} · {labels ? "Doctor / Patient labels on" : "no speaker labels"}
            </p>
          </section>
          <Panel title="Detected so far" icon={<Sparkles />} className="md:min-h-0 md:flex-1 md:overflow-y-auto">
            {labels && <p className="-mt-1 mb-3 text-xs text-ink-3">Medicines and tests come from the doctor&apos;s lines only.</p>}
            <Detected label="Complaints and diagnosis" items={complaints} />
            <Detected label="Medicines" items={medicines} />
            <Detected label="Tests" items={tests} />
            <Detected
              label="Findings, diet, exercise and follow-up"
              items={instructions ? [`${instructions} noted; shown on the next screen`] : []}
            />
          </Panel>
        </div>
      </div>

      <div className="sticky bottom-0 -mx-4 flex shrink-0 gap-2 border-t border-line bg-bg/95 px-4 py-3 backdrop-blur md:static md:mx-0 md:justify-end md:border-0 md:bg-transparent md:p-0">
        {phase === "paused" || phase === "error" || phase === "idle" ? (
          <button onClick={start} disabled={busy} className={`${btn.secondary} flex-1 md:flex-none md:min-w-32`}>
            {phase === "paused" ? "Resume" : phase === "error" ? "Try again" : "Start recording"}
          </button>
        ) : (
          <button onClick={pause} disabled={!recording} className={`${btn.secondary} flex-1 md:flex-none md:min-w-32`}>
            {phase === "pausing" ? "Pausing…" : "Pause"}
          </button>
        )}
        <button onClick={end} disabled={phase === "ending" || phase === "starting"} className={`${btn.primary} flex-1 md:flex-none md:min-w-44`}>
          {phase === "ending" && <Spinner />}
          {phase === "ending" ? "Preparing prescription…" : "End consultation"}
        </button>
      </div>
    </div>
  );
}

const STATE_TEXT: Record<Phase, string> = {
  idle: "Ready",
  starting: "Starting",
  recording: "Recording",
  pausing: "Pausing",
  paused: "Paused",
  ending: "Finishing",
  error: "Stopped",
};

function Detected({ label, items }: { label: string; items: string[] }) {
  return (
    <div className="mb-3 last:mb-0">
      <div className="mb-1 text-xs text-ink-3">{label}</div>
      <div className="flex flex-wrap gap-1">
        {items.length ? items.map((i) => <Pill key={i}>{i}</Pill>) : <span className="text-xs text-ink-3">—</span>}
      </div>
    </div>
  );
}

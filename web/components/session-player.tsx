"use client";

import { ScrollText } from "lucide-react";
import { useRef, useState } from "react";
import type { Utterance } from "@/lib/types";
import { TranscriptLine } from "./transcript";
import { Panel } from "./ui";

/** Recording player + transcript; clicking a line plays it, the line being played is outlined. */
export function SessionPlayer({ sessionId, utterances, hasAudio }: { sessionId: number; utterances: Utterance[]; hasAudio: boolean }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [time, setTime] = useState(-1);
  const playing = utterances.find((u) => time >= u.start_s && time < u.end_s)?.id;

  return (
    <>
      {hasAudio ? (
        <audio
          ref={audio}
          controls
          preload="metadata"
          src={`/api/sessions/${sessionId}/audio`}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          className="w-full"
        />
      ) : (
        <p className="text-sm text-ink-3">No audio was recorded for this session.</p>
      )}
      <Panel title="Transcript" icon={<ScrollText />} action={<span className="text-xs text-ink-3">For your records only · never printed</span>} className="mt-4">
        <div className="space-y-3">
          {utterances.length === 0 && <p className="py-8 text-center text-sm text-ink-3">No speech was transcribed.</p>}
          {utterances.map((u) => (
            <TranscriptLine
              key={u.id}
              u={u}
              active={u.id === playing}
              onClick={
                hasAudio
                  ? () => {
                      if (!audio.current) return;
                      audio.current.currentTime = u.start_s;
                      audio.current.play();
                    }
                  : undefined
              }
            />
          ))}
        </div>
      </Panel>
    </>
  );
}

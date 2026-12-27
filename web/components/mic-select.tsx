"use client";

import { useEffect, useState } from "react";
import { listMics, saveMicId, savedMicId } from "@/lib/mic";

/** Microphone picker. The choice is remembered in this browser (device ids are per browser). */
export function MicSelect({ id }: { id?: string }) {
  const [mics, setMics] = useState<{ id: string; label: string }[]>([]);
  const [value, setValue] = useState("");
  const [needsPermission, setNeedsPermission] = useState(false);
  const [remembered, setRemembered] = useState(false);

  function apply(list: { id: string; label: string }[]) {
    setMics(list);
    // Browsers hide device names until the page has been allowed to use the microphone.
    setNeedsPermission(list.length > 0 && list.every((m) => m.label.startsWith("Microphone ")));
    setValue(savedMicId());
  }
  const load = () => listMics().catch(() => []).then(apply);

  useEffect(() => {
    listMics()
      .catch(() => [])
      .then(apply);
  }, []);

  async function allow() {
    try {
      const s = await navigator.mediaDevices.getUserMedia({ audio: true });
      s.getTracks().forEach((t) => t.stop());
    } catch {}
    load();
  }

  return (
    <div>
      <select
        id={id}
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          saveMicId(e.target.value);
          setRemembered(true);
        }}
        className="h-11 w-full rounded-lg border border-line bg-surface px-3 text-sm"
      >
        <option value="">System default microphone</option>
        {mics
          .filter((m) => m.id && m.id !== "default")
          .map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
      </select>
      {remembered && <p className="mt-1 text-xs text-ok" role="status">Remembered on this browser.</p>}
      {needsPermission && (
        <button type="button" onClick={allow} className="mt-1 min-h-10 text-xs text-ink-2 underline underline-offset-2">
          Allow microphone access to see device names
        </button>
      )}
    </div>
  );
}

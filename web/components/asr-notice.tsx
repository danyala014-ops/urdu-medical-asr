import type { AsrHealth } from "@/lib/types";
import { Notice } from "./ui";

/** Shown wherever recording needs the speech server, with the exact command that fixes it. */
export function AsrNotice({ health }: { health: AsrHealth }) {
  if (health.ok) return null;
  return (
    <Notice tone="error" title="The speech model is not running, so consultations can't be recorded yet.">
      Open a terminal in the project folder and run{" "}
      <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs text-ink">.venv-linux/bin/python -m medquill.app.server</code>
      , wait about 20 seconds, then refresh this page.
    </Notice>
  );
}

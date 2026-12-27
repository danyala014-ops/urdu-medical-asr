import "server-only";
import type { AsrHealth, Extraction, RxItem, RxKind } from "./types";

// The Python speech server (../asr_server.py). It only listens on this laptop.
export const ASR_URL = process.env.ASR_URL ?? "http://127.0.0.1:8765";

export class AsrDown extends Error {
  constructor() {
    super("The speech server is not running. Start it with:  python -m medquill.app.server");
  }
}

export async function asrFetch(path: string, init?: RequestInit) {
  let res: Response;
  try {
    res = await fetch(ASR_URL + path, { ...init, cache: "no-store" });
  } catch {
    throw new AsrDown();
  }
  const data = await res.json().catch(() => ({ error: `speech server answered ${res.status}` }));
  if (!res.ok) throw new Error(data.error ?? `speech server answered ${res.status}`);
  return data;
}

export async function asrHealth(): Promise<AsrHealth> {
  try {
    return await asrFetch("/health", { signal: AbortSignal.timeout(2000) });
  } catch (e) {
    return { ok: false, error: (e as Error).message };
  }
}

/**
 * fast: keyword rules (instant; the live "Detected so far" panel).
 * full: the local LLM on the speech server (~10-60 s; end of consultation, "Detect again").
 */
export async function extract(lines: { role: string | null; text: string }[], mode: "fast" | "full" = "fast"): Promise<Extraction> {
  const raw = await asrFetch("/extract", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lines, mode }),
  });
  return normalizeExtraction(raw);
}

type Raw = Record<string, unknown>;
const list = (v: unknown) =>
  (Array.isArray(v) ? v : []).map((x: Raw) => ({ name: String(x?.name ?? ""), detail: String(x?.detail ?? "") }));

/**
 * Every field present, whatever the speech server sends: a server started before an update of
 * medquill/prescription/rules.py answers in the older shape (symptoms with kind, advice), which must not break the app.
 */
export function normalizeExtraction(raw: Raw): Extraction {
  const old = (Array.isArray(raw.symptoms) ? raw.symptoms : []) as Raw[];
  return {
    complaints: raw.complaints ? list(raw.complaints) : list(old.filter((s) => s.kind !== "diagnosis")),
    findings: list(raw.findings),
    diagnoses: raw.diagnoses ? list(raw.diagnoses) : list(old.filter((s) => s.kind === "diagnosis")),
    medicines: list(raw.medicines),
    tests: list(raw.tests),
    diet: list(raw.diet ?? raw.advice), // servers before 2026-10-22 sent diet advice as "advice"
    advice: raw.diet ? list(raw.advice) : [],
    lifestyle: list(raw.lifestyle),
    followup: list(raw.followup),
    suggestions: list(raw.suggestions),
    vitals: raw.vitals && typeof raw.vitals === "object" ? (raw.vitals as Extraction["vitals"]) : {},
    method: typeof raw.method === "string" ? raw.method : "rules",
  };
}

/** Draft prescription -> rows for the review screen. Patient suggestions start unticked. */
export function extractionToItems(x: Extraction): RxItem[] {
  const groups: [RxKind, { name: string; detail: string }[]][] = [
    ["complaint", x.complaints],
    ["finding", x.findings],
    ["diagnosis", x.diagnoses],
    ["medicine", x.medicines],
    ["test", x.tests],
    ["diet", x.diet],
    ["lifestyle", x.lifestyle],
    ["followup", x.followup],
    ["advice", x.advice],
    ["suggestion", x.suggestions],
  ];
  return groups.flatMap(([kind, list]) =>
    (list ?? []).map((it) => ({ kind, name: it.name, detail: it.detail ?? "", included: kind !== "suggestion" })),
  );
}

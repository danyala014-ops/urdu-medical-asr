import "server-only";
import fs from "node:fs";
import path from "node:path";
import { db } from "./db";
import type { Session } from "./types";

// Doctor's voiceprint, written by medquill/asr/speakers.py / the speech server (repo folder voices/).
const DOCTOR_PRINT = path.resolve(/*turbopackIgnore: true*/ process.env.VOICES_DIR ?? path.join(process.cwd(), "..", "voices"), "doctor.npy");

export function doctorRegistered() {
  return fs.existsSync(DOCTOR_PRINT);
}

export function stats() {
  const one = (sql: string) => (db.prepare(sql).get() as { n: number }).n;
  return {
    today: one("SELECT COUNT(*) n FROM sessions WHERE date(created_at, 'localtime') = date('now', 'localtime')"),
    saved: one("SELECT COUNT(*) n FROM sessions WHERE status = 'saved'"),
    total: one("SELECT COUNT(*) n FROM sessions"),
    patients: one("SELECT COUNT(*) n FROM patients"),
  };
}

export type SessionRow = Session & { preview: string | null; medicines: string | null; lines?: number };

/** Sessions newest first, optionally filtered by patient name or date text (e.g. "12 Oct", "2026-10-12"). */
export function listSessions(opts: { q?: string; limit?: number } = {}): SessionRow[] {
  const q = (opts.q ?? "").trim().toLowerCase();
  const rows = db
    .prepare(
      `SELECT s.*,
        (SELECT text FROM utterances u WHERE u.session_id = s.id ORDER BY start_s LIMIT 1) AS preview,
        (SELECT group_concat(name, ', ') FROM rx_items r WHERE r.session_id = s.id AND r.kind = 'medicine' AND r.included = 1) AS medicines
       FROM sessions s ORDER BY s.created_at DESC LIMIT ?`,
    )
    .all(q ? 1000 : (opts.limit ?? 50)) as SessionRow[];
  if (!q) return rows;
  return rows
    .filter((s) => {
      const d = new Date(s.created_at);
      const dates = [
        s.created_at.slice(0, 10),
        d.toLocaleDateString("en-GB", { day: "numeric", month: "short" }),
        d.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }),
      ].map((x) => x.toLowerCase());
      return s.patient.toLowerCase().includes(q) || dates.some((x) => x.includes(q));
    })
    .slice(0, opts.limit ?? 50);
}

/** Consultations not finished yet (still recording, or prescription not confirmed), oldest first. */
export function listUnfinished(): SessionRow[] {
  return db
    .prepare(
      `SELECT s.*, NULL AS preview,
        (SELECT COUNT(*) FROM utterances u WHERE u.session_id = s.id) AS lines,
        (SELECT group_concat(name, ', ') FROM rx_items r WHERE r.session_id = s.id AND r.kind = 'medicine' AND r.included = 1) AS medicines
       FROM sessions s WHERE s.status != 'saved' ORDER BY s.created_at LIMIT 20`,
    )
    .all() as SessionRow[];
}

export function sessionHref(s: Pick<Session, "id" | "status">) {
  if (s.status === "recording") return `/consultation/${s.id}`;
  if (s.status === "draft") return `/sessions/${s.id}/review`;
  return `/sessions/${s.id}`;
}

import "server-only";
import Database from "better-sqlite3";
import fs from "node:fs";
import path from "node:path";
import { RX_KINDS } from "./rx";
import type { Patient, RxItem, Session, Settings, Utterance, Vitals } from "./types";

export type * from "./types";

// Everything stays on this laptop: the database and each consultation's audio live in web/data/.
export const DATA_DIR = path.resolve(/*turbopackIgnore: true*/ process.env.DATA_DIR ?? path.join(process.cwd(), "data"));
export const AUDIO_DIR = path.join(DATA_DIR, "audio");

const SCHEMA = `
CREATE TABLE IF NOT EXISTS patients (
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL,
  phone       TEXT NOT NULL DEFAULT '',
  gender      TEXT NOT NULL DEFAULT '' CHECK (gender IN ('', 'Male', 'Female', 'Other')),
  birth_year  INTEGER,
  city        TEXT NOT NULL DEFAULT '',
  created_at  TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(name COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS sessions (
  id          INTEGER PRIMARY KEY,
  patient     TEXT NOT NULL DEFAULT '',
  status      TEXT NOT NULL DEFAULT 'recording' CHECK (status IN ('recording', 'draft', 'saved')),
  labels      INTEGER NOT NULL DEFAULT 1,
  model       TEXT NOT NULL DEFAULT '',
  created_at  TEXT NOT NULL,
  ended_at    TEXT,
  saved_at    TEXT,
  duration_s  REAL NOT NULL DEFAULT 0,
  stream_offset_s REAL NOT NULL DEFAULT 0,
  patient_id  INTEGER REFERENCES patients(id) ON DELETE SET NULL,
  vitals      TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(vitals))
) STRICT;
CREATE TABLE IF NOT EXISTS utterances (
  id          INTEGER PRIMARY KEY,
  session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role        TEXT CHECK (role IN ('Doctor', 'Patient', '?')),
  text        TEXT NOT NULL,
  score       REAL,
  terms       TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(terms)),
  start_s     REAL NOT NULL,
  end_s       REAL NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS idx_utterances_session ON utterances(session_id, start_s);
CREATE TABLE IF NOT EXISTS rx_items (
  id          INTEGER PRIMARY KEY,
  session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  kind        TEXT NOT NULL CHECK (kind IN (${RX_KINDS.map((k) => `'${k}'`).join(", ")})),
  name        TEXT NOT NULL,
  detail      TEXT NOT NULL DEFAULT '',
  included    INTEGER NOT NULL DEFAULT 1,
  position    INTEGER NOT NULL DEFAULT 0
) STRICT;
CREATE INDEX IF NOT EXISTS idx_rx_items_session ON rx_items(session_id, kind, position);
CREATE TABLE IF NOT EXISTS settings (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
) STRICT;
`;

function open() {
  fs.mkdirSync(AUDIO_DIR, { recursive: true });
  const db = new Database(path.join(DATA_DIR, "app.db"));
  db.pragma("journal_mode = WAL");
  db.pragma("foreign_keys = ON");
  db.exec(SCHEMA);
  migrateRxKinds(db);
  addColumn(db, "sessions", "patient_id", "INTEGER REFERENCES patients(id) ON DELETE SET NULL");
  addColumn(db, "sessions", "vitals", "TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(vitals))");
  db.exec("CREATE INDEX IF NOT EXISTS idx_sessions_patient ON sessions(patient_id, created_at)");
  return db;
}

/** Columns added after the first version: add them to older databases. */
function addColumn(db: Database.Database, table: string, column: string, definition: string) {
  const cols = db.prepare(`PRAGMA table_info(${table})`).all() as { name: string }[];
  if (!cols.some((c) => c.name === column)) db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${definition}`);
}

/**
 * Databases made before 2026-10-22 only allowed the kinds symptom/diagnosis/medicine/test/advice.
 * SQLite can't change a CHECK constraint, so the table is rebuilt (symptom -> complaint).
 */
function migrateRxKinds(db: Database.Database) {
  const sql = (db.prepare("SELECT sql FROM sqlite_master WHERE name = 'rx_items'").get() as { sql: string }).sql;
  if (RX_KINDS.every((k) => sql.includes(`'${k}'`))) return;
  db.transaction(() => {
    db.exec("ALTER TABLE rx_items RENAME TO rx_items_old");
    db.exec(SCHEMA);
    db.exec(`INSERT INTO rx_items (id, session_id, kind, name, detail, included, position)
             SELECT id, session_id, CASE kind WHEN 'symptom' THEN 'complaint' ELSE kind END, name, detail, included, position
             FROM rx_items_old`);
    db.exec("DROP TABLE rx_items_old");
    db.exec(SCHEMA); // re-creates the index that went away with the old table
  })();
}

// One connection per server process (kept on globalThis so dev hot-reloads don't open more).
const g = globalThis as unknown as { __db?: Database.Database };
export const db = (g.__db ??= open());

export const now = () => new Date().toISOString();

export function getSession(id: number) {
  return db.prepare("SELECT * FROM sessions WHERE id = ?").get(id) as Session | undefined;
}

export function getUtterances(sessionId: number): Utterance[] {
  const rows = db
    .prepare("SELECT * FROM utterances WHERE session_id = ? ORDER BY start_s, id")
    .all(sessionId) as (Omit<Utterance, "terms"> & { terms: string })[];
  return rows.map((r) => ({ ...r, terms: JSON.parse(r.terms) }));
}

export function getRxItems(sessionId: number): RxItem[] {
  const rows = db
    .prepare("SELECT id, kind, name, detail, included FROM rx_items WHERE session_id = ? ORDER BY position, id")
    .all(sessionId) as (Omit<RxItem, "included"> & { included: number })[];
  return rows.map((r) => ({ ...r, included: r.included === 1 }));
}

export function replaceRxItems(sessionId: number, items: RxItem[]) {
  const insert = db.prepare(
    "INSERT INTO rx_items (session_id, kind, name, detail, included, position) VALUES (?, ?, ?, ?, ?, ?)",
  );
  db.transaction(() => {
    db.prepare("DELETE FROM rx_items WHERE session_id = ?").run(sessionId);
    items.forEach((it, i) => insert.run(sessionId, it.kind, it.name.trim(), it.detail.trim(), it.included ? 1 : 0, i));
  })();
}


export function getSettings(): Settings {
  const rows = db.prepare("SELECT key, value FROM settings").all() as { key: string; value: string }[];
  const s = Object.fromEntries(rows.map((r) => [r.key, r.value]));
  return {
    labels: s.labels !== "0",
    doctor_name: s.doctor_name ?? "",
    doctor_title: s.doctor_title ?? "",
    clinic: s.clinic ?? "",
    clinic_footer: s.clinic_footer ?? "",
  };
}

export function saveSettings(s: Settings) {
  const put = db.prepare(
    "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
  );
  db.transaction(() => {
    put.run("labels", s.labels ? "1" : "0");
    put.run("doctor_name", s.doctor_name.trim());
    put.run("doctor_title", s.doctor_title.trim());
    put.run("clinic", s.clinic.trim());
    put.run("clinic_footer", s.clinic_footer.trim());
  })();
}

/** Raw 16 kHz 16-bit mono PCM of a consultation, appended chunk by chunk while recording. */
export const pcmPath = (sessionId: number) => path.join(AUDIO_DIR, `session_${sessionId}.pcm`);

export function recordedSeconds(sessionId: number) {
  try {
    return fs.statSync(pcmPath(sessionId)).size / 32000;
  } catch {
    return 0;
  }
}

// ---------------------------------------------------------------- patients

export function getPatient(id: number) {
  return db.prepare("SELECT * FROM patients WHERE id = ?").get(id) as Patient | undefined;
}

/** By patient ID (digits, leading zeros allowed), phone, or part of the name. Recent visitors first. */
export function searchPatients(q: string, limit = 8): (Patient & { last_visit: string | null; visits: number })[] {
  const term = q.trim();
  const id = /^0*\d+$/.test(term) ? Number(term) : -1;
  const digits = term.replace(/\D/g, "");
  return db
    .prepare(
      `SELECT p.*, MAX(s.created_at) AS last_visit, COUNT(s.id) AS visits
       FROM patients p LEFT JOIN sessions s ON s.patient_id = p.id
       WHERE ? = '' OR p.id = ? OR p.name LIKE ? OR (? != '' AND replace(replace(p.phone, '-', ''), ' ', '') LIKE ?)
       GROUP BY p.id ORDER BY (p.id = ?) DESC, last_visit IS NULL, last_visit DESC, p.created_at DESC LIMIT ?`,
    )
    .all(term, id, `%${term}%`, digits.length >= 3 ? digits : "", `%${digits}%`, id, limit) as (Patient & {
    last_visit: string | null;
    visits: number;
  })[];
}

export type PatientInput = { name: string; phone: string; gender: string; age: string; city: string };

function patientRow(p: PatientInput) {
  const age = Number.parseInt(p.age, 10);
  return {
    name: p.name.trim().slice(0, 120),
    phone: p.phone.trim().slice(0, 40),
    gender: ["Male", "Female", "Other"].includes(p.gender) ? p.gender : "",
    birth_year: Number.isFinite(age) && age >= 0 && age < 130 ? new Date().getFullYear() - age : null,
    city: p.city.trim().slice(0, 80),
  };
}

export function createPatient(p: PatientInput) {
  const r = patientRow(p);
  return Number(
    db
      .prepare("INSERT INTO patients (name, phone, gender, birth_year, city, created_at) VALUES (?, ?, ?, ?, ?, ?)")
      .run(r.name, r.phone, r.gender, r.birth_year, r.city, now()).lastInsertRowid,
  );
}

export function updatePatient(id: number, p: PatientInput) {
  const r = patientRow(p);
  db.transaction(() => {
    db.prepare("UPDATE patients SET name = ?, phone = ?, gender = ?, birth_year = ?, city = ? WHERE id = ?").run(
      r.name, r.phone, r.gender, r.birth_year, r.city, id,
    );
    db.prepare("UPDATE sessions SET patient = ? WHERE patient_id = ?").run(r.name, id); // keep lists in step
  })();
}

/** The patient's consultations before `before` (an ISO date), newest first. */
export function previousVisits(patientId: number, before: string, limit = 3) {
  return db
    .prepare("SELECT id, created_at, status FROM sessions WHERE patient_id = ? AND created_at < ? ORDER BY created_at DESC LIMIT ?")
    .all(patientId, before, limit) as Pick<Session, "id" | "created_at" | "status">[];
}

export function sessionVitals(s: Pick<Session, "vitals">): Vitals {
  try {
    return JSON.parse(s.vitals || "{}");
  } catch {
    return {};
  }
}

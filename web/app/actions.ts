"use server";

import fs from "node:fs";
import { revalidatePath } from "next/cache";
import { redirect } from "next/navigation";
import { extract, extractionToItems } from "@/lib/asr";
import {
  createPatient,
  db,
  getPatient,
  getSession,
  getUtterances,
  now,
  pcmPath,
  type PatientInput,
  replaceRxItems,
  saveSettings,
  updatePatient,
} from "@/lib/db";
import { RX_KINDS } from "@/lib/rx";
import type { Role, RxItem, Vitals } from "@/lib/types";

function patientInput(formData: FormData, prefix = ""): PatientInput {
  const f = (k: string) => String(formData.get(prefix + k) ?? "");
  return { name: f("name"), phone: f("phone"), gender: f("gender"), age: f("age"), city: f("city") };
}

/**
 * Starts a consultation for a registered patient (patient_id), a patient registered here
 * (new_name, new_phone, ...), or a walk-in without a record (neither).
 */
export async function startConsultation(formData: FormData) {
  const labels = formData.get("labels") === "on";
  let patientId: number | null = Number(formData.get("patient_id")) || null;
  if (!patientId && String(formData.get("new_name") ?? "").trim()) patientId = createPatient(patientInput(formData, "new_"));
  const name = patientId ? (getPatient(patientId)?.name ?? "") : "";
  const row = db
    .prepare("INSERT INTO sessions (patient, patient_id, labels, created_at) VALUES (?, ?, ?, ?)")
    .run(name, patientId, labels ? 1 : 0, now());
  redirect(`/consultation/${row.lastInsertRowid}`);
}

/** Register a patient (no id) or update their details, from the Patients pages. */
export async function savePatient(formData: FormData) {
  const input = patientInput(formData);
  if (!input.name.trim()) throw new Error("name is required");
  const id = Number(formData.get("id")) || null;
  if (id) updatePatient(id, input);
  const saved = id ?? createPatient(input);
  redirect(`/patients/${saved}?saved=1`);
}

function cleanItems(items: RxItem[]): RxItem[] {
  return items
    .filter((it) => RX_KINDS.includes(it.kind) && typeof it.name === "string" && it.name.trim())
    .map((it) => ({
      kind: it.kind,
      name: it.name.slice(0, 500),
      detail: String(it.detail ?? "").slice(0, 500),
      included: Boolean(it.included),
    }));
}

/** Save draft keeps the session a draft; Confirm saves it. A ticked patient suggestion becomes a medicine. */
const VITAL_KEYS = ["bp", "pulse", "temp", "rr", "height", "weight"] as const;

export async function savePrescription(sessionId: number, items: RxItem[], confirm: boolean, vitals: Vitals = {}) {
  const session = getSession(sessionId);
  if (!session) throw new Error("consultation not found");
  const clean = Object.fromEntries(
    VITAL_KEYS.map((k) => [k, String(vitals[k] ?? "").trim().slice(0, 30)]).filter(([, v]) => v),
  );
  db.prepare("UPDATE sessions SET vitals = ? WHERE id = ?").run(JSON.stringify(clean), sessionId);
  const rows = cleanItems(items).map((it) =>
    confirm && it.kind === "suggestion" && it.included ? { ...it, kind: "medicine" as const } : it,
  );
  replaceRxItems(sessionId, rows);
  if (confirm) {
    db.prepare("UPDATE sessions SET status = 'saved', saved_at = ? WHERE id = ?").run(now(), sessionId);
    redirect(`/sessions/${sessionId}/saved`);
  }
  if (session.status === "recording") db.prepare("UPDATE sessions SET status = 'draft' WHERE id = ?").run(sessionId);
  redirect("/?draft=1");
}

/** Detect the prescription again from the (possibly corrected) transcript. */
export async function redetect(sessionId: number): Promise<{ items?: RxItem[]; vitals?: Vitals; error?: string }> {
  try {
    const lines = getUtterances(sessionId).map((u) => ({ role: u.role, text: u.text }));
    const x = await extract(lines, "full");
    return { items: extractionToItems(x), vitals: x.vitals ?? {} };
  } catch (e) {
    return { error: (e as Error).message };
  }
}

/** The doctor corrects a line's text or who said it. */
export async function updateUtterance(id: number, change: { text?: string; role?: Role }) {
  if (change.text !== undefined) {
    const text = change.text.trim().slice(0, 5000);
    if (text) db.prepare("UPDATE utterances SET text = ? WHERE id = ?").run(text, id);
    else db.prepare("DELETE FROM utterances WHERE id = ?").run(id);
  }
  if (change.role && ["Doctor", "Patient", "?"].includes(change.role)) {
    db.prepare("UPDATE utterances SET role = ? WHERE id = ?").run(change.role, id);
  }
}

export async function saveSettingsAction(formData: FormData) {
  saveSettings({
    labels: formData.get("labels") === "on",
    doctor_name: String(formData.get("doctor_name") ?? "").slice(0, 120),
    doctor_title: String(formData.get("doctor_title") ?? "").slice(0, 200),
    clinic: String(formData.get("clinic") ?? "").slice(0, 200),
    clinic_footer: String(formData.get("clinic_footer") ?? "").slice(0, 300),
  });
  redirect("/settings?saved=1");
}

export async function deleteSession(sessionId: number, back: "/sessions" | "/" = "/sessions") {
  db.prepare("DELETE FROM sessions WHERE id = ?").run(sessionId);
  fs.rmSync(pcmPath(sessionId), { force: true });
  redirect(back === "/" ? "/" : "/sessions");
}

/** Link a consultation started without a record to a found or newly registered patient. */
export async function attachPatient(sessionId: number, formData: FormData) {
  let patientId: number | null = Number(formData.get("patient_id")) || null;
  if (!patientId && String(formData.get("new_name") ?? "").trim()) patientId = createPatient(patientInput(formData, "new_"));
  if (!patientId) return;
  db.prepare("UPDATE sessions SET patient_id = ?, patient = ? WHERE id = ?").run(patientId, getPatient(patientId)?.name ?? "", sessionId);
  revalidatePath(`/sessions/${sessionId}/review`);
}

// Types shared by server code and client components (no database imports here).

export type Role = "Doctor" | "Patient" | "?";
export type SessionStatus = "recording" | "draft" | "saved";
export type { RxKind } from "./rx";
import type { RxKind } from "./rx";

export type Session = {
  id: number;
  patient: string;
  status: SessionStatus;
  labels: number;
  model: string;
  created_at: string;
  ended_at: string | null;
  saved_at: string | null;
  duration_s: number;
  stream_offset_s: number;
  patient_id: number | null;
  vitals: string; // JSON of Vitals
};

export type Patient = {
  id: number;
  name: string;
  phone: string;
  gender: "" | "Male" | "Female" | "Other";
  birth_year: number | null;
  city: string;
  created_at: string;
};

/** As written on the prescription slip; free text so "150/90" or "5 ft 4 in" stay as said. */
export type Vitals = Partial<Record<"bp" | "pulse" | "temp" | "rr" | "height" | "weight", string>>;

export type Utterance = {
  id: number;
  session_id: number;
  role: Role | null;
  text: string;
  score: number | null;
  terms: string[];
  start_s: number;
  end_s: number;
};

export type RxItem = {
  id?: number;
  kind: RxKind;
  name: string;
  detail: string;
  included: boolean;
};

export type Settings = { labels: boolean; doctor_name: string; doctor_title: string; clinic: string; clinic_footer: string };

type ExtractedItem = { name: string; detail: string };

/** Draft prescription as returned by the speech server's /extract (medquill/prescription/rules.py). */
export type Extraction = {
  complaints: ExtractedItem[];
  findings: ExtractedItem[];
  diagnoses: ExtractedItem[];
  medicines: ExtractedItem[];
  tests: ExtractedItem[];
  diet: ExtractedItem[];
  lifestyle: ExtractedItem[];
  followup: ExtractedItem[];
  advice: ExtractedItem[];
  suggestions: ExtractedItem[];
  method?: string; // "rules" or the local LLM's name
  vitals?: Vitals;
};

export type AsrHealth = {
  ok: boolean;
  model?: string;
  doctor_registered?: boolean;
  enroll_text?: string;
  enroll_seconds?: number;
  error?: string;
};

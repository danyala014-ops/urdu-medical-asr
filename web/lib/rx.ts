// The sections of a prescription, in the order they are reviewed and printed.
// One list for the review screen, the session page, the PDF and the database.

export const RX_KINDS = [
  "complaint",
  "finding",
  "diagnosis",
  "medicine",
  "test",
  "diet",
  "lifestyle",
  "followup",
  "advice",
  "suggestion",
] as const;
export type RxKind = (typeof RX_KINDS)[number];

export type RxSection = {
  kind: Exclude<RxKind, "suggestion">;
  label: string; // heading on screen and in the PDF
  layout: "chips" | "rows" | "text"; // chips: short names; rows: name + detail; text: a sentence each
  add: string;
  placeholder: string;
  detail?: string; // placeholder of the detail field (rows only)
};

export const RX_SECTIONS: RxSection[] = [
  { kind: "complaint", label: "Complaints", layout: "chips", add: "Add complaint", placeholder: "e.g. headache" },
  { kind: "finding", label: "Findings", layout: "text", add: "Add finding", placeholder: "e.g. BP 150/95, chest clear" },
  { kind: "diagnosis", label: "Diagnosis", layout: "chips", add: "Add diagnosis", placeholder: "e.g. hypertension" },
  { kind: "medicine", label: "Medicines", layout: "rows", add: "Add medicine", placeholder: "Medicine", detail: "Dose · when · how long" },
  { kind: "test", label: "Tests", layout: "rows", add: "Add test", placeholder: "Test" },
  { kind: "diet", label: "Diet: what to eat and avoid", layout: "text", add: "Add diet advice", placeholder: "e.g. چینی بند کر دیں" },
  { kind: "lifestyle", label: "Exercise and lifestyle", layout: "text", add: "Add exercise or habit", placeholder: "e.g. روزانہ 30 منٹ walk کریں" },
  { kind: "followup", label: "Follow-up", layout: "text", add: "Add follow-up", placeholder: "e.g. ایک ہفتے بعد دوبارہ آئیں" },
  { kind: "advice", label: "Other instructions", layout: "text", add: "Add instruction", placeholder: "Instruction" },
];

// Small display helpers shared by server and client components.

/**
 * Direction of a line: right to left as soon as it contains Urdu, even when it starts with an
 * English word ("Panadol 500 mg دن میں دو بار"). dir="auto" looks only at the first letter.
 */
export const textDir = (text: string): "rtl" | "ltr" => (/[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text) ? "rtl" : "ltr");

export function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function shortDate(iso: string) {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

export function longDate(iso: string) {
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export const patientName = (name: string) => name.trim() || "Unnamed patient";

/** Patient ID as printed on the slip: 000123. */
export const patientNo = (id: number) => String(id).padStart(6, "0");

export function patientAge(birthYear: number | null) {
  return birthYear ? new Date().getFullYear() - birthYear : null;
}

/** "Female · 49 y · Rabwah" */
export function patientSummary(p: { gender: string; birth_year: number | null; city?: string; phone?: string }) {
  const age = patientAge(p.birth_year);
  return [p.gender, age != null ? `${age} y` : "", p.city, p.phone].filter(Boolean).join(" · ");
}

/** Height as written ("5 ft 4 in", "5'4", "164 cm", "1.64 m") -> metres; null if unclear. */
export function heightMetres(h = ""): number | null {
  const s = h.toLowerCase();
  let m = /(\d+(?:\.\d+)?)\s*cm/.exec(s);
  if (m) return Number(m[1]) / 100;
  m = /(\d)\s*(?:ft|feet|foot|'|فٹ)\s*(\d{1,2})?/.exec(s);
  if (m) return (Number(m[1]) * 12 + Number(m[2] ?? 0)) * 0.0254;
  m = /(\d+(?:\.\d+)?)\s*m\b/.exec(s);
  if (m) return Number(m[1]);
  const n = Number.parseFloat(s);
  if (!Number.isFinite(n)) return null;
  return n > 100 ? n / 100 : n < 3 ? n : null; // "164" -> cm, "1.64" -> m
}

export function bmi(height?: string, weight?: string) {
  const h = heightMetres(height);
  const w = Number.parseFloat(weight ?? "");
  if (!h || !Number.isFinite(w) || h < 0.5 || h > 2.5) return "";
  return (w / (h * h)).toFixed(1);
}

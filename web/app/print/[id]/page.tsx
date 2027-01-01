import { notFound } from "next/navigation";
import { connection } from "next/server";
import type { ReactNode } from "react";
import { Suspense } from "react";
import { PrintButton } from "@/components/print-button";
import { getPatient, getRxItems, getSession, getSettings, previousVisits, sessionVitals } from "@/lib/db";
import { bmi, patientAge, patientName, patientNo, textDir } from "@/lib/format";
import { RX_SECTIONS, type RxKind } from "@/lib/rx";
import type { RxItem } from "@/lib/types";

export const metadata = { title: "Prescription" };

// The printed prescription slip (A4), laid out like a hospital OPD slip: clinic header, patient
// details, last visits, vitals table, then Investigations / Diagnosis beside the Prescription,
// signature and footer. The browser's "Save as PDF" turns it into the PDF. In print the slip is
// 262 mm tall (A4 minus margins, with room for the browser's own header line) so it fits one page.
// The consultation transcript and audio are never printed: they are for the doctor only and stay in
// the database (utterances) and data/audio/, shown on the session page.
export default function PrintPage({ params }: PageProps<"/print/[id]">) {
  return (
    <Suspense>
      <Slip params={params} />
    </Suspense>
  );
}

const LEFT: RxKind[] = ["complaint", "finding", "diagnosis", "test"];
const RIGHT: RxKind[] = ["medicine", "diet", "lifestyle", "followup", "advice"];
const LABELS: Partial<Record<RxKind, string>> = { test: "Investigations advised" };

const slipDate = (d: Date) =>
  d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" }).replace(/ /g, "/").toUpperCase();
const printStamp = (d: Date) =>
  `${d.toLocaleDateString("en-GB").replace(/\//g, "-")} ${d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`;

async function Slip({ params }: { params: PageProps<"/print/[id]">["params"] }) {
  await connection();
  const id = Number((await params).id);
  const session = getSession(id);
  if (!session) notFound();
  const settings = getSettings();
  const patient = session.patient_id ? getPatient(session.patient_id) : undefined;
  const visits = patient ? previousVisits(patient.id, session.created_at) : [];
  const vitals = sessionVitals(session);
  const items = getRxItems(id).filter((i) => i.included && i.name.trim());
  const age = patient ? patientAge(patient.birth_year) : null;

  return (
    <div className="min-h-screen bg-muted print:bg-white">
      <div className="no-print sticky top-0 z-10 flex flex-wrap items-center justify-between gap-3 border-b border-line bg-surface px-4 py-3">
        <p className="text-xs text-ink-3">
          In the print window choose <b>Save as PDF</b>, paper <b>A4</b>, and untick <b>Headers and footers</b>.
        </p>
        <div className="flex items-center gap-4">
          <PrintButton />
        </div>
      </div>

      <div className="slip mx-auto my-6 flex w-[210mm] max-w-full flex-col bg-white px-[12mm] py-[10mm] text-[13px] text-black shadow print:my-0 print:h-[262mm] print:p-0 print:shadow-none">
        {/* Clinic header */}
        <header className="border-b-2 border-black pb-2 text-center">
          <h1 className="text-[22px] font-bold tracking-tight">{settings.clinic || "Clinic name (set it in Settings)"}</h1>
        </header>

        {/* Slip and patient details */}
        <div className="mt-2 grid grid-cols-[1fr_auto] gap-x-6 text-[12.5px]">
          <Field label="Slip No">{String(id).padStart(12, "0")}</Field>
          <Field label="Print Date">{printStamp(new Date())}</Field>
        </div>
        <div className="mt-1 grid grid-cols-[auto_1fr_auto_auto] gap-x-5 gap-y-0.5 text-[12.5px]">
          <Field label="Patient ID">{patient ? patientNo(patient.id) : "—"}</Field>
          <Field label="Name">{patient?.name || patientName(session.patient)}</Field>
          <Field label="City">{patient?.city || "—"}</Field>
          <Field label="Gender / Age">
            {[patient?.gender, age != null ? `${age}` : ""].filter(Boolean).join(" / ") || "—"}
          </Field>
          <Field label="Doctor" className="col-span-2">
            {settings.doctor_name || "—"}
          </Field>
          <Field label="Phone">{patient?.phone || "—"}</Field>
          <Field label="Visit Date">{slipDate(new Date(session.created_at))}</Field>
        </div>

        {/* Last visits */}
        <div className="mt-2 grid grid-cols-[auto_1fr] gap-x-6 text-[12px]">
          <span className="font-bold">Last Visit Information</span>
          <span>{visits.length ? visits.map((v) => slipDate(new Date(v.created_at))).join("     ") : "First visit"}</span>
        </div>

        {/* Vitals */}
        <table className="mt-3 w-full table-fixed border-collapse text-center text-[12.5px]">
          <thead>
            <tr>
              {["B.P", "Pulse", "Temp.", "R.R.", "Height", "Weight", "B.M.I"].map((h) => (
                <th key={h} className="border border-black py-1 font-bold">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              {[vitals.bp, vitals.pulse, vitals.temp, vitals.rr, vitals.height, vitals.weight, bmi(vitals.height, vitals.weight)].map(
                (v, i) => (
                  <td key={i} className="h-8 border border-black px-1">
                    {v || ""}
                  </td>
                ),
              )}
            </tr>
          </tbody>
        </table>

        {/* Investigations / Diagnosis | Prescription */}
        <div className="mt-3 grid min-h-[140mm] flex-1 grid-cols-[2fr_3fr] print:min-h-0">
          <section className="border-r border-black pr-4">
            <h2 className="mb-2 text-[13px] font-bold">Investigations / Diagnosis</h2>
            <Sections kinds={LEFT} items={items} />
          </section>
          <section className="pl-5">
            <h2 className="mb-2 flex items-baseline gap-2 text-[13px] font-bold">
              Prescription <span className="font-serif text-[20px] leading-none">℞</span>
            </h2>
            <Sections kinds={RIGHT} items={items} numbered="medicine" />
          </section>
        </div>

        {/* Signature */}
        <div className="mt-6 flex justify-end">
          <div className="w-64 text-center">
            <div className="h-12" />
            <div className="border-t border-black pt-1 text-[12.5px] font-bold">{settings.doctor_name || "Doctor's signature"}</div>
            {settings.doctor_title && <div className="text-[11px]">{settings.doctor_title}</div>}
            {session.status !== "saved" && <div className="mt-1 text-[11px] text-warn">Draft: not confirmed by the doctor</div>}
          </div>
        </div>

        {/* Footer */}
        <footer className="mt-4 border-t-2 border-black pt-1.5 text-center text-[11px]">
          {settings.clinic_footer || " "}
          <div className="mt-0.5 text-[9.5px] text-neutral-500">Transcribed offline by {session.model || "omni-ft"} · reviewed by the doctor</div>
        </footer>
      </div>

    </div>
  );
}

function Field({ label, children, className = "" }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={`min-w-0 whitespace-nowrap ${className}`}>
      <span className="font-bold">{label}: </span>
      <span>{children}</span>
    </div>
  );
}

/** The given prescription sections, each with a small heading; medicines numbered like a written Rx. */
function Sections({ kinds, items, numbered }: { kinds: RxKind[]; items: RxItem[]; numbered?: RxKind }) {
  const groups = RX_SECTIONS.filter((s) => kinds.includes(s.kind))
    .map((s) => ({ ...s, list: items.filter((i) => i.kind === s.kind) }))
    .filter((g) => g.list.length);
  if (!groups.length) return null;
  return (
    <div className="space-y-3">
      {groups.map((g) => (
        <div key={g.kind} className="break-inside-avoid">
          <h3 className="text-[11px] font-bold uppercase tracking-wide text-neutral-600">{LABELS[g.kind] ?? g.label}</h3>
          {g.layout === "chips" ? (
            <p className="mt-0.5">{g.list.map((i) => i.name).join(", ")}</p>
          ) : (
            <ol className="mt-0.5 space-y-1">
              {g.list.map((i, n) => (
                <li key={n} dir={g.layout === "text" ? textDir(i.name) : "auto"} className={`flex gap-2 ${g.layout === "text" ? "urdu-input leading-relaxed" : ""}`}>
                  <span className="shrink-0">{g.kind === numbered ? `${n + 1}.` : "•"}</span>
                  <span>
                    <span className={g.kind === numbered ? "font-bold" : ""}>{i.name}</span>
                    {i.detail && <span> · {i.detail}</span>}
                  </span>
                </li>
              ))}
            </ol>
          )}
        </div>
      ))}
    </div>
  );
}

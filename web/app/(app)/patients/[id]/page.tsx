import { CalendarDays, IdCard, Mic } from "lucide-react";
import Link from "next/link";
import { notFound } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";
import { savePatient } from "@/app/actions";
import { PatientFields } from "@/components/patient-fields";
import { SubmitButton } from "@/components/submit-button";
import { Avatar, ButtonLink, Notice, PageHeader, PageSkeleton, Panel, StatusPill } from "@/components/ui";
import { db, getPatient } from "@/lib/db";
import { duration, patientNo, patientSummary, shortDate } from "@/lib/format";
import { sessionHref } from "@/lib/sessions";
import type { Session } from "@/lib/types";

export const metadata = { title: "Patient" };

export default function PatientPage({ params, searchParams }: PageProps<"/patients/[id]">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <PatientDetail params={params} searchParams={searchParams} />
    </Suspense>
  );
}

async function PatientDetail({
  params,
  searchParams,
}: {
  params: PageProps<"/patients/[id]">["params"];
  searchParams: PageProps<"/patients/[id]">["searchParams"];
}) {
  await connection();
  const id = Number((await params).id);
  const saved = (await searchParams).saved === "1";
  const patient = getPatient(id);
  if (!patient) notFound();
  const visits = db
    .prepare(
      `SELECT s.*, (SELECT group_concat(name, ', ') FROM rx_items r WHERE r.session_id = s.id AND r.kind = 'medicine' AND r.included = 1) AS medicines
       FROM sessions s WHERE s.patient_id = ? ORDER BY s.created_at DESC`,
    )
    .all(id) as (Session & { medicines: string | null })[];

  return (
    <>
      <PageHeader
        title={
          <span className="flex items-center gap-3">
            <Avatar name={patient.name} className="!size-12 !text-base" />
            {patient.name}
          </span>
        }
        subtitle={`Patient ID ${patientNo(id)}${patientSummary(patient) ? ` · ${patientSummary(patient)}` : ""}`}>
        <ButtonLink href={`/consultation/new?patient=${id}`}>
          <Mic /> Start consultation
        </ButtonLink>
      </PageHeader>
      {saved && (
        <div className="mb-4">
          <Notice tone="ok" title="Patient details saved." />
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Panel title={`Visits (${visits.length})`} icon={<CalendarDays />}>
          {visits.length === 0 ? (
            <p className="py-6 text-center text-sm text-ink-3">No consultations yet.</p>
          ) : (
            <ul className="divide-y divide-line">
              {visits.map((v) => (
                <li key={v.id}>
                  <Link href={sessionHref(v)} className="flex min-h-14 items-center justify-between gap-3 py-2 hover:bg-muted/50">
                    <span className="min-w-0">
                      <span className="block text-sm font-medium">{shortDate(v.created_at)}</span>
                      <span className="block truncate text-xs text-ink-3">{v.medicines || duration(v.duration_s)}</span>
                    </span>
                    <StatusPill status={v.status} />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Panel>

        <Panel title="Details" icon={<IdCard />}>
          <form action={savePatient} className="space-y-4">
            <input type="hidden" name="id" value={id} />
            <PatientFields patient={patient} />
            <div className="flex justify-end">
              <SubmitButton variant="secondary" pendingText="Saving…">
                Save details
              </SubmitButton>
            </div>
          </form>
        </Panel>
      </div>
    </>
  );
}

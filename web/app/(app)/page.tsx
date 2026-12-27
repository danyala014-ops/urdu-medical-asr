import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { startConsultation } from "@/app/actions";
import { AsrNotice } from "@/components/asr-notice";
import { DeleteButton } from "@/components/delete-button";
import { PatientPicker } from "@/components/patient-picker";
import { SubmitButton } from "@/components/submit-button";
import { ButtonLink, linkBtn, Notice, PageHeader, PageSkeleton, Panel, Pill, StatusPill } from "@/components/ui";
import { asrHealth } from "@/lib/asr";
import { getSettings } from "@/lib/db";
import { duration, patientName, shortDate } from "@/lib/format";
import { doctorRegistered, listSessions, listUnfinished, sessionHref, stats } from "@/lib/sessions";

export default function DashboardPage({ searchParams }: PageProps<"/">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <Dashboard searchParams={searchParams} />
    </Suspense>
  );
}

async function Dashboard({ searchParams }: { searchParams: PageProps<"/">["searchParams"] }) {
  await connection();
  const { draft } = await searchParams;
  const s = stats();
  const registered = doctorRegistered();
  const labels = getSettings().labels && registered;
  const unfinished = listUnfinished();
  const recent = listSessions({ limit: 6 }).filter((r) => r.status === "saved");
  const health = await asrHealth();

  return (
    <>
      <PageHeader title="Dashboard" subtitle={`${s.today} consultation${s.today === 1 ? "" : "s"} today · ${s.saved} prescriptions saved`} />

      <div className="space-y-4">
        {draft && <Notice tone="ok" title="Draft saved.">You can finish it any time from “Waiting for you” below.</Notice>}
        <AsrNotice health={health} />

        {/* The one main action: start a consultation, right here, in one step. */}
        <Panel title="Start a consultation">
          <form action={startConsultation} className="flex flex-col gap-3">
            <PatientPicker />
            {labels && <input type="hidden" name="labels" value="on" />}
            <SubmitButton disabled={!health.ok} pendingText="Starting…" className="w-full sm:ml-auto sm:w-auto sm:min-w-56">
              Start consultation
            </SubmitButton>
          </form>
          <p className="mt-2 flex flex-wrap items-center gap-x-1 text-xs text-ink-3">
            {labels ? "Lines will be labelled Doctor / Patient." : "Lines will not be labelled Doctor / Patient."}
            <Link href="/consultation/new" className={`${linkBtn} text-xs`}>
              Microphone and other options
            </Link>
          </p>
        </Panel>

        {!registered && (
          <Notice
            tone="info"
            title="Register your voice once (about 30 seconds)"
            action={
              <ButtonLink href="/register" variant="secondary">
                Register voice
              </ButtonLink>
            }
          >
            Then every line is labelled Doctor or Patient, and the prescription is taken from your lines only.
          </Notice>
        )}

        {unfinished.length > 0 && (
          <Panel title={`Waiting for you (${unfinished.length})`}>
            <ul className="divide-y divide-line">
              {unfinished.map((r) => {
                const empty = !r.lines;
                return (
                  <li key={r.id} className="flex items-center gap-3">
                    <Link href={sessionHref(r)} className="flex min-h-14 min-w-0 flex-1 items-center justify-between gap-3 py-2 hover:bg-muted/50">
                      <span className="min-w-0">
                        <span className="block truncate text-sm font-medium">{patientName(r.patient)}</span>
                        <span className="block truncate text-xs text-ink-3">
                          {shortDate(r.created_at)} · {empty ? "Nothing recorded" : r.duration_s > 0 ? duration(r.duration_s) : `${r.lines} line${r.lines === 1 ? "" : "s"} so far`}
                          {r.medicines ? ` · ${r.medicines}` : ""}
                        </span>
                      </span>
                      <span className="flex shrink-0 items-center gap-3">
                        <span className="hidden sm:inline-flex">
                          <StatusPill status={r.status} />
                        </span>
                        <span className="text-sm font-medium underline underline-offset-4">
                          {r.status === "recording" ? "Continue" : "Review"}
                        </span>
                      </span>
                    </Link>
                    {/* Consultations started by mistake: clear them away in one click. */}
                    {empty && (
                      <DeleteButton
                        sessionId={r.id}
                        back="/"
                        label="Discard"
                        question="Discard this empty consultation? Nothing was recorded in it."
                        className="inline-flex min-h-10 shrink-0 items-center text-sm text-ink-3 underline underline-offset-4 hover:text-rec"
                      />
                    )}
                  </li>
                );
              })}
            </ul>
          </Panel>
        )}

        <Panel
          title="Recently saved"
          action={
            s.total > 0 && (
              <Link href="/sessions" className={linkBtn}>
                All sessions
              </Link>
            )
          }
        >
          {recent.length === 0 ? (
            <p className="py-6 text-center text-sm text-ink-3">Saved prescriptions will appear here.</p>
          ) : (
            <ul className="divide-y divide-line">
              {recent.map((r) => (
                <li key={r.id}>
                  <Link href={sessionHref(r)} className="flex min-h-14 items-center justify-between gap-3 py-2 hover:bg-muted/50">
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium">{patientName(r.patient)}</span>
                      <span className="block truncate text-xs text-ink-3">{r.medicines || "No medicines"}</span>
                    </span>
                    <span className="flex shrink-0 items-center gap-2 text-xs text-ink-3">
                      <span className="hidden tabular-nums sm:inline">{duration(r.duration_s)}</span>
                      <Pill>{shortDate(r.created_at)}</Pill>
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>
    </>
  );
}

import { ArrowRight, CalendarCheck, ClipboardList, FileCheck2, Mic, SlidersHorizontal, Users } from "lucide-react";
import Link from "next/link";
import { connection } from "next/server";
import type { ReactNode } from "react";
import { Suspense } from "react";
import { startConsultation } from "@/app/actions";
import { AsrNotice } from "@/components/asr-notice";
import { DeleteButton } from "@/components/delete-button";
import { PatientPicker } from "@/components/patient-picker";
import { SubmitButton } from "@/components/submit-button";
import { Avatar, ButtonLink, IconTile, linkBtn, Notice, PageSkeleton, Panel } from "@/components/ui";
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

function greeting() {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 17 ? "Good afternoon" : "Good evening";
}

async function Dashboard({ searchParams }: { searchParams: PageProps<"/">["searchParams"] }) {
  await connection();
  const { draft } = await searchParams;
  const s = stats();
  const settings = getSettings();
  const registered = doctorRegistered();
  const labels = settings.labels && registered;
  const unfinished = listUnfinished();
  const recent = listSessions({ limit: 6 }).filter((r) => r.status === "saved");
  const health = await asrHealth();
  const today = new Date().toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });

  return (
    <>
      <header className="animate-in mb-8">
        <p className="text-sm font-medium text-accent">{today}</p>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight md:text-[30px]">
          {greeting()}
          {settings.doctor_name ? `, ${settings.doctor_name}` : ""}
        </h1>
        <p className="mt-1 text-sm text-ink-2">Record the consultation, check the draft, print the slip.</p>
      </header>

      <div className="space-y-5">
        {draft && <Notice tone="ok" title="Draft saved.">You can finish it any time from “Waiting for you” below.</Notice>}
        <AsrNotice health={health} />

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Stat icon={<CalendarCheck />} label="Today" value={s.today} hint="consultations" />
          <Stat icon={<ClipboardList />} label="Waiting" value={unfinished.length} hint="to finish" tone={unfinished.length ? "warn" : "ink"} />
          <Stat icon={<FileCheck2 />} label="Saved" value={s.saved} hint="prescriptions" tone="ok" />
          <Stat icon={<Users />} label="Patients" value={s.patients} hint="registered" href="/patients" />
        </div>

        <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
          {/* The one main action: start a consultation, right here, in one step. */}
          <section className="relative overflow-hidden rounded-2xl border border-line/80 bg-surface p-5 shadow-card md:p-6">
            <div className="pointer-events-none absolute -right-16 -top-20 size-56 rounded-full bg-accent/[0.07]" aria-hidden />
            <div className="relative mb-5 flex items-start gap-3">
              <span className="inline-flex size-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-teal-500 to-teal-700 text-white shadow-brand">
                <Mic className="size-5" />
              </span>
              <div>
                <h2 className="text-lg font-semibold tracking-tight">Start a consultation</h2>
                <p className="text-sm text-ink-2">Pick the patient, or start straight away for a walk-in.</p>
              </div>
            </div>
            <form action={startConsultation} className="relative flex flex-col gap-3">
              <PatientPicker />
              {labels && <input type="hidden" name="labels" value="on" />}
              <SubmitButton disabled={!health.ok} pendingText="Starting…" className="mt-1 h-12 w-full text-[15px]">
                <Mic /> Start consultation
              </SubmitButton>
            </form>
            <div className="relative mt-3 flex flex-wrap items-center justify-between gap-x-3 text-xs text-ink-3">
              <span>{labels ? "Lines will be labelled Doctor / Patient." : "Lines will not be labelled Doctor / Patient."}</span>
              <Link href="/consultation/new" className={`${linkBtn} text-xs`}>
                <SlidersHorizontal className="!size-3.5" /> Microphone and options
              </Link>
            </div>
          </section>

          <div className="space-y-5">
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

            <Panel title={`Waiting for you${unfinished.length ? ` · ${unfinished.length}` : ""}`} icon={<ClipboardList />}>
              {unfinished.length === 0 ? (
                <p className="rounded-xl bg-muted/70 py-6 text-center text-sm text-ink-3">All caught up. Nothing to finish.</p>
              ) : (
                <ul className="-mx-2 space-y-0.5">
                  {unfinished.map((r) => {
                    const empty = !r.lines;
                    return (
                      <li key={r.id} className="flex items-center gap-1">
                        <Link
                          href={sessionHref(r)}
                          className="group flex min-h-14 min-w-0 flex-1 items-center gap-3 rounded-xl px-2 py-2 transition-colors hover:bg-muted"
                        >
                          <Avatar name={r.patient} className="!size-9 !text-xs" />
                          <span className="min-w-0 flex-1">
                            <span className="block truncate text-sm font-medium">{patientName(r.patient)}</span>
                            <span className="block truncate text-xs text-ink-3">
                              {shortDate(r.created_at)} ·{" "}
                              {empty ? "Nothing recorded" : r.duration_s > 0 ? duration(r.duration_s) : `${r.lines} line${r.lines === 1 ? "" : "s"} so far`}
                              {r.medicines ? ` · ${r.medicines}` : ""}
                            </span>
                          </span>
                          <span className="flex items-center gap-0.5 text-sm font-medium text-accent">
                            {r.status === "recording" ? "Continue" : "Review"}
                            <ArrowRight className="size-4 transition-transform group-hover:translate-x-0.5" />
                          </span>
                        </Link>
                        {/* Consultations started by mistake: clear them away in one click. */}
                        {empty && (
                          <DeleteButton
                            sessionId={r.id}
                            back="/"
                            label="Discard"
                            question="Discard this empty consultation? Nothing was recorded in it."
                            className="inline-flex min-h-11 shrink-0 items-center rounded-lg px-2 text-xs font-medium text-ink-3 hover:bg-rec/5 hover:text-rec"
                          />
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </Panel>
          </div>
        </div>

        <Panel
          title="Recently saved"
          icon={<FileCheck2 />}
          action={
            s.total > 0 && (
              <Link href="/sessions" className={linkBtn}>
                All sessions <ArrowRight />
              </Link>
            )
          }
        >
          {recent.length === 0 ? (
            <p className="rounded-xl bg-muted/70 py-6 text-center text-sm text-ink-3">Saved prescriptions will appear here.</p>
          ) : (
            <ul className="-mx-2 grid gap-1 sm:grid-cols-2">
              {recent.map((r) => (
                <li key={r.id}>
                  <Link href={sessionHref(r)} className="flex min-h-14 items-center gap-3 rounded-xl px-2 py-2 transition-colors hover:bg-muted">
                    <Avatar name={r.patient} className="!size-9 !text-xs" />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-medium">{patientName(r.patient)}</span>
                      <span className="block truncate text-xs text-ink-3">{r.medicines || "No medicines"}</span>
                    </span>
                    <span className="shrink-0 text-right text-xs text-ink-3">
                      <span className="block">{shortDate(r.created_at)}</span>
                      <span className="block tabular-nums">{duration(r.duration_s)}</span>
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

function Stat({
  icon,
  label,
  value,
  hint,
  tone = "accent",
  href,
}: {
  icon: ReactNode;
  label: string;
  value: number;
  hint: string;
  tone?: "accent" | "warn" | "ok" | "ink";
  href?: string;
}) {
  const body = (
    <>
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-ink-2">{label}</span>
        <IconTile tone={tone}>{icon}</IconTile>
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className="text-[28px] font-semibold leading-none tracking-tight tabular-nums">{value}</span>
        <span className="text-xs text-ink-3">{hint}</span>
      </div>
    </>
  );
  const cls = "animate-in block rounded-2xl border border-line/80 bg-surface p-4 shadow-card";
  return href ? (
    <Link href={href} className={`${cls} transition-shadow hover:shadow-lift`}>
      {body}
    </Link>
  ) : (
    <div className={cls}>{body}</div>
  );
}

import { ChevronRight, History } from "lucide-react";
import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { SearchBox } from "@/components/search-box";
import { Avatar, ButtonLink, EmptyState, PageHeader, PageSkeleton, StatusPill } from "@/components/ui";
import { duration, patientName, shortDate } from "@/lib/format";
import { listSessions, sessionHref } from "@/lib/sessions";

export const metadata = { title: "Past sessions" };

export default function SessionsPage({ searchParams }: PageProps<"/sessions">) {
  return (
    <>
      <PageHeader title="Sessions" subtitle="Every consultation, newest first. Search by patient or date." />
      <Suspense fallback={<PageSkeleton />}>
        <Sessions searchParams={searchParams} />
      </Suspense>
    </>
  );
}

async function Sessions({ searchParams }: { searchParams: PageProps<"/sessions">["searchParams"] }) {
  await connection();
  const q = String((await searchParams).q ?? "");
  const sessions = listSessions({ q, limit: 200 });

  return (
    <>
      <div className="mb-4">
        <SearchBox initial={q} placeholder="Search by patient or date, e.g. Ali or 12 Oct" />
      </div>
      {sessions.length === 0 ? (
        <EmptyState icon={<History />} title={q ? `No sessions match “${q}”` : "No sessions yet"}>
          {q ? "Try a shorter name or another date." : (
            <ButtonLink href="/consultation/new" className="mt-3">
              Start a consultation
            </ButtonLink>
          )}
        </EmptyState>
      ) : (
        <ul className="divide-y divide-line overflow-hidden rounded-2xl border border-line/80 bg-surface shadow-card">
          {sessions.map((s) => (
            <li key={s.id}>
              <Link href={sessionHref(s)} className="group flex min-h-[68px] items-center gap-3 px-4 py-3 transition-colors hover:bg-muted/70">
                <Avatar name={s.patient} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">{patientName(s.patient)}</span>
                  <span className="block truncate text-xs text-ink-3">
                    {/* bdi: Urdu previews keep their own direction without jumping to the right edge */}
                    <bdi>{s.medicines || s.preview || "No speech transcribed"}</bdi>
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-3">
                  <StatusPill status={s.status} />
                  <span className="hidden w-16 text-right text-xs text-ink-3 sm:block">
                    <span className="block font-medium text-ink-2">{shortDate(s.created_at)}</span>
                    <span className="block tabular-nums">{duration(s.duration_s)}</span>
                  </span>
                  <ChevronRight className="size-4 text-ink-3 transition-transform group-hover:translate-x-0.5" />
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

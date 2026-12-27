import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { SearchBox } from "@/components/search-box";
import { ButtonLink, PageHeader, PageSkeleton, Pill, StatusPill } from "@/components/ui";
import { duration, patientName, shortDate } from "@/lib/format";
import { listSessions, sessionHref } from "@/lib/sessions";

export const metadata = { title: "Past sessions" };

export default function SessionsPage({ searchParams }: PageProps<"/sessions">) {
  return (
    <>
      <PageHeader title="Past sessions" />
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
        <div className="py-12 text-center">
          <p className="text-sm text-ink-3">{q ? `No sessions match “${q}”. Try a shorter name or another date.` : "No sessions yet."}</p>
          {!q && (
            <ButtonLink href="/consultation/new" className="mt-4">
              Start a consultation
            </ButtonLink>
          )}
        </div>
      ) : (
        <ul className="space-y-2">
          {sessions.map((s) => (
            <li key={s.id}>
              <Link
                href={sessionHref(s)}
                className="flex min-h-16 items-center justify-between gap-3 rounded-xl border border-line bg-surface p-3 hover:border-ink-3"
              >
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium">{patientName(s.patient)}</span>
                  <span className="block truncate text-xs text-ink-3" dir="auto">
                    {s.medicines || s.preview || "No speech transcribed"}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-1.5">
                  <span className="hidden text-xs tabular-nums text-ink-3 sm:inline">{duration(s.duration_s)}</span>
                  <StatusPill status={s.status} />
                  <Pill>{shortDate(s.created_at)}</Pill>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

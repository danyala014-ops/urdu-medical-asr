import { ChevronRight, UserPlus, Users } from "lucide-react";
import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { SearchBox } from "@/components/search-box";
import { Avatar, ButtonLink, EmptyState, PageHeader, PageSkeleton } from "@/components/ui";
import { searchPatients } from "@/lib/db";
import { patientNo, patientSummary, shortDate } from "@/lib/format";

export const metadata = { title: "Patients" };

export default function PatientsPage({ searchParams }: PageProps<"/patients">) {
  return (
    <>
      <PageHeader title="Patients" subtitle="Everyone you have seen, with their visits and details.">
        <ButtonLink href="/patients/new">
          <UserPlus /> Register patient
        </ButtonLink>
      </PageHeader>
      <Suspense fallback={<PageSkeleton />}>
        <Patients searchParams={searchParams} />
      </Suspense>
    </>
  );
}

async function Patients({ searchParams }: { searchParams: PageProps<"/patients">["searchParams"] }) {
  await connection();
  const q = String((await searchParams).q ?? "");
  const patients = searchPatients(q, 200);

  return (
    <>
      <div className="mb-4">
        <SearchBox initial={q} placeholder="Search by name, phone or patient ID" />
      </div>
      {patients.length === 0 ? (
        <EmptyState icon={<Users />} title={q ? `No patient matches “${q}”` : "No patients yet"}>
          {q ? "Check the spelling, or search by phone or ID." : "Register one here, or while starting a consultation."}
        </EmptyState>
      ) : (
        <ul className="divide-y divide-line overflow-hidden rounded-2xl border border-line/80 bg-surface shadow-card">
          {patients.map((p) => (
            <li key={p.id}>
              <Link href={`/patients/${p.id}`} className="group flex min-h-[68px] items-center gap-3 px-4 py-3 transition-colors hover:bg-muted/70">
                <Avatar name={p.name} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-sm font-medium">{p.name}</span>
                  <span className="block truncate text-xs text-ink-3">
                    ID {patientNo(p.id)}
                    {patientSummary(p) && ` · ${patientSummary(p)}`}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-3 text-xs text-ink-3">
                  <span className="hidden text-right sm:block">
                    <span className="block font-medium text-ink-2">
                      {p.visits} visit{p.visits === 1 ? "" : "s"}
                    </span>
                    {p.last_visit && <span className="block">last {shortDate(p.last_visit)}</span>}
                  </span>
                  <ChevronRight className="size-4 transition-transform group-hover:translate-x-0.5" />
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

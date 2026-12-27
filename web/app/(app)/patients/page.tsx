import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { SearchBox } from "@/components/search-box";
import { ButtonLink, PageHeader, PageSkeleton, Pill } from "@/components/ui";
import { searchPatients } from "@/lib/db";
import { patientNo, patientSummary, shortDate } from "@/lib/format";

export const metadata = { title: "Patients" };

export default function PatientsPage({ searchParams }: PageProps<"/patients">) {
  return (
    <>
      <PageHeader title="Patients">
        <ButtonLink href="/patients/new">+ Register new patient</ButtonLink>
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
        <p className="py-12 text-center text-sm text-ink-3">
          {q ? `No patient matches “${q}”.` : "No patients yet. Register one, or when starting a consultation."}
        </p>
      ) : (
        <ul className="space-y-2">
          {patients.map((p) => (
            <li key={p.id}>
              <Link
                href={`/patients/${p.id}`}
                className="flex min-h-16 items-center justify-between gap-3 rounded-xl border border-line bg-surface p-3 hover:border-ink-3"
              >
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium">{p.name}</span>
                  <span className="block truncate text-xs text-ink-3">
                    ID {patientNo(p.id)}
                    {patientSummary(p) && ` · ${patientSummary(p)}`}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-2 text-xs text-ink-3">
                  <span className="hidden sm:inline">{p.visits} visit{p.visits === 1 ? "" : "s"}</span>
                  {p.last_visit && <Pill>{shortDate(p.last_visit)}</Pill>}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

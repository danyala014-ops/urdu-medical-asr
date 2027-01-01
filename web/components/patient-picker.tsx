"use client";

import { Search, UserPlus, X } from "lucide-react";
import { useEffect, useState } from "react";
import { patientNo, patientSummary, shortDate } from "@/lib/format";
import type { Patient } from "@/lib/types";
import { PatientFields } from "./patient-fields";
import { Spinner } from "./submit-button";
import { Avatar, field } from "./ui";

type Found = Patient & { last_visit: string | null; visits: number };

/**
 * Step 1 of a consultation: find the patient (name, phone or ID) or register a new one.
 * Submits `patient_id` for a registered patient, or `new_name`, `new_phone`, … for a new one.
 */
export function PatientPicker({ initial }: { initial?: Found | null }) {
  const [mode, setMode] = useState<"search" | "new">("search");
  const [q, setQ] = useState("");
  const [results, setResults] = useState<Found[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [picked, setPicked] = useState<Found | null>(initial ?? null);

  useEffect(() => {
    if (picked || mode !== "search") return;
    const ctrl = new AbortController();
    const t = setTimeout(() => {
      setLoading(true);
      fetch(`/api/patients?q=${encodeURIComponent(q)}`, { signal: ctrl.signal })
        .then((r) => r.json())
        .then((list) => setResults(list))
        .catch(() => {})
        .finally(() => setLoading(false));
    }, 200);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [q, picked, mode]);

  if (picked) {
    return (
      <div className="animate-in flex items-center gap-3 rounded-xl border border-accent/40 bg-accent-soft/60 p-3 ring-1 ring-accent/10">
        <input type="hidden" name="patient_id" value={picked.id} />
        <Avatar name={picked.name} />
        <div className="min-w-0 flex-1">
          <div className="truncate font-medium">{picked.name}</div>
          <div className="truncate text-xs text-ink-2">
            ID {patientNo(picked.id)} · {patientSummary(picked) || "no details"}
            {picked.last_visit ? ` · last visit ${shortDate(picked.last_visit)}` : " · first visit"}
          </div>
        </div>
        <button
          type="button"
          onClick={() => setPicked(null)}
          className="inline-flex min-h-11 shrink-0 items-center gap-1 rounded-lg px-2.5 text-sm font-medium text-ink-2 hover:bg-white hover:text-ink"
        >
          <X className="size-4" /> Change
        </button>
      </div>
    );
  }

  if (mode === "new") {
    return (
      <div>
        <div className="mb-3 flex items-center justify-between">
          <p className="flex items-center gap-2 text-sm font-semibold">
            <UserPlus className="size-4 text-accent" /> Register a new patient
          </p>
          <button type="button" onClick={() => setMode("search")} className="min-h-11 rounded-lg px-2.5 text-sm font-medium text-accent hover:bg-accent-soft">
            Search instead
          </button>
        </div>
        <PatientFields prefix="new_" autoFocus />
        <p className="mt-2 text-xs text-ink-3">The patient gets an ID and is saved when you start the consultation.</p>
      </div>
    );
  }

  return (
    <div>
      <div className="relative">
        <Search className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Search by name, phone or patient ID"
          aria-label="Search patients"
          autoComplete="off"
          className={`${field} pl-10 pr-10`}
        />
        {loading && (
          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-ink-3">
            <Spinner />
          </span>
        )}
      </div>
      <ul className="mt-2 max-h-72 divide-y divide-line overflow-y-auto rounded-xl border border-line bg-surface empty:hidden">
        {results?.map((p) => (
          <li key={p.id}>
            <button
              type="button"
              onClick={() => setPicked(p)}
              className="flex min-h-14 w-full items-center gap-3 px-3 py-2 text-left transition-colors hover:bg-muted"
            >
              <Avatar name={p.name} className="!size-8 !text-xs" />
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium">{p.name}</span>
                <span className="block truncate text-xs text-ink-3">
                  ID {patientNo(p.id)}
                  {patientSummary(p) && ` · ${patientSummary(p)}`}
                </span>
              </span>
              <span className="shrink-0 text-xs text-ink-3">{p.last_visit ? shortDate(p.last_visit) : "new"}</span>
            </button>
          </li>
        ))}
      </ul>
      {results && results.length === 0 && (
        <p className="mt-2 text-sm text-ink-3">{q ? `No patient found for “${q}”.` : "No patients registered yet."}</p>
      )}
      {!q && <p className="mt-2 text-xs text-ink-3">Walk-in without a record? Just start without choosing.</p>}
      <button
        type="button"
        onClick={() => setMode("new")}
        className="mt-3 flex min-h-11 w-full items-center justify-center gap-2 rounded-xl border border-dashed border-ink-3/50 text-sm font-medium text-ink-2 transition-colors hover:border-accent hover:bg-accent-soft/50 hover:text-accent"
      >
        <UserPlus className="size-4" /> Register new patient
      </button>
    </div>
  );
}

import type { Patient } from "@/lib/types";
import { patientAge } from "@/lib/format";

import { field } from "./ui";

/** Name, phone, age, gender, city. `prefix` lets the same fields sit in another form (new_name, …). */
export function PatientFields({ prefix = "", patient, autoFocus }: { prefix?: string; patient?: Patient; autoFocus?: boolean }) {
  const age = patient ? patientAge(patient.birth_year) : null;
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      <label className="sm:col-span-2">
        <span className="mb-1.5 block text-sm font-medium text-ink-2">
          Full name <span className="text-rec">*</span>
        </span>
        <input name={`${prefix}name`} required defaultValue={patient?.name} autoFocus={autoFocus} autoComplete="off" className={field} />
      </label>
      <label>
        <span className="mb-1.5 block text-sm font-medium text-ink-2">Phone</span>
        <input name={`${prefix}phone`} type="tel" inputMode="tel" defaultValue={patient?.phone} placeholder="03xx-xxxxxxx" className={field} />
      </label>
      <label>
        <span className="mb-1.5 block text-sm font-medium text-ink-2">City</span>
        <input name={`${prefix}city`} defaultValue={patient?.city} className={field} />
      </label>
      <label>
        <span className="mb-1.5 block text-sm font-medium text-ink-2">Age (years)</span>
        <input name={`${prefix}age`} type="number" min={0} max={129} inputMode="numeric" defaultValue={age ?? ""} className={field} />
      </label>
      <fieldset>
        <legend className="mb-1.5 block text-sm font-medium text-ink-2">Gender</legend>
        <div className="flex gap-2">
          {["Male", "Female", "Other"].map((g) => (
            <label key={g} className="flex h-11 flex-1 cursor-pointer items-center justify-center rounded-xl border border-line bg-surface text-sm shadow-card transition-colors hover:bg-muted has-[:checked]:border-accent has-[:checked]:bg-accent-soft has-[:checked]:font-semibold has-[:checked]:text-accent has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-accent">
              <input type="radio" name={`${prefix}gender`} value={g} defaultChecked={patient?.gender === g} className="sr-only" />
              {g}
            </label>
          ))}
        </div>
      </fieldset>
    </div>
  );
}

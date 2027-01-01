import { User } from "lucide-react";
import Link from "next/link";
import { attachPatient } from "@/app/actions";
import { patientNo, patientSummary } from "@/lib/format";
import type { Patient } from "@/lib/types";
import { PatientPicker } from "./patient-picker";
import { SubmitButton } from "./submit-button";
import { linkBtn, Panel } from "./ui";

/** Who the prescription is for. A walk-in consultation can be given a patient record here. */
export function PatientCard({ sessionId, patient }: { sessionId: number; patient: Patient | undefined }) {
  if (patient) {
    return (
      <Panel
        title="Patient"
        icon={<User />}
        action={
          <Link href={`/patients/${patient.id}`} className={linkBtn}>
            Edit details
          </Link>
        }
      >
        <p className="font-medium">{patient.name}</p>
        <p className="text-sm text-ink-2">
          ID {patientNo(patient.id)}
          {patientSummary(patient) && ` · ${patientSummary(patient)}`}
        </p>
      </Panel>
    );
  }
  return (
    <Panel title="Patient" icon={<User />}>
      <p className="mb-3 text-sm text-ink-2">This consultation has no patient yet. Choose or register one so the slip shows their details.</p>
      <form action={attachPatient.bind(null, sessionId)} className="space-y-3">
        <PatientPicker />
        <SubmitButton variant="secondary" pendingText="Saving…" className="w-full">
          Use this patient
        </SubmitButton>
      </form>
    </Panel>
  );
}

import Link from "next/link";
import { savePatient } from "@/app/actions";
import { PatientFields } from "@/components/patient-fields";
import { SubmitButton } from "@/components/submit-button";
import { linkBtn, PageHeader, Panel } from "@/components/ui";

export const metadata = { title: "Register patient" };

export default function NewPatientPage() {
  return (
    <div className="mx-auto max-w-lg">
      <PageHeader title="Register new patient" subtitle="The patient gets an ID that is printed on every prescription." />
      <form action={savePatient} className="space-y-4">
        <Panel>
          <PatientFields autoFocus />
        </Panel>
        <SubmitButton pendingText="Saving…" className="w-full">
          Register patient
        </SubmitButton>
        <div className="text-center">
          <Link href="/patients" className={linkBtn}>
            Cancel
          </Link>
        </div>
      </form>
    </div>
  );
}

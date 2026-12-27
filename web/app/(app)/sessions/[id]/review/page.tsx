import { notFound, redirect } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";
import { ReviewEditor } from "@/components/review-editor";
import { FlowSteps, PageHeader, PageSkeleton, StatusPill } from "@/components/ui";
import { PatientCard } from "@/components/patient-card";
import { getPatient, getRxItems, getSession, getUtterances, sessionVitals } from "@/lib/db";
import { patientName } from "@/lib/format";

export const metadata = { title: "Review prescription" };

export default function ReviewPage({ params }: PageProps<"/sessions/[id]/review">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <Review params={params} />
    </Suspense>
  );
}

async function Review({ params }: { params: PageProps<"/sessions/[id]/review">["params"] }) {
  await connection();
  const id = Number((await params).id);
  const session = getSession(id);
  if (!session) notFound();
  if (session.status === "recording") redirect(`/consultation/${id}`);
  return (
    <>
      {session.status !== "saved" && <FlowSteps current={1} />}
      <PageHeader
        title={`Review prescription · ${patientName(session.patient)}`}
        subtitle="Untick anything you don't want, correct names or doses, then confirm."
      >
        <StatusPill status={session.status} />
      </PageHeader>
      <ReviewEditor
        sessionId={id}
        utterances={getUtterances(id)}
        items={getRxItems(id)}
        vitals={sessionVitals(session)}
        patientCard={<PatientCard sessionId={id} patient={session.patient_id ? getPatient(session.patient_id) : undefined} />}
        labels={session.labels === 1}
        saved={session.status === "saved"}
      />
    </>
  );
}

import { notFound, redirect } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";
import { LiveConsultation } from "@/components/live-consultation";
import { PageSkeleton } from "@/components/ui";
import { getSession, getUtterances, recordedSeconds } from "@/lib/db";

export const metadata = { title: "Live consultation" };

export default function ConsultationPage({ params }: PageProps<"/consultation/[id]">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <Consultation params={params} />
    </Suspense>
  );
}

async function Consultation({ params }: { params: PageProps<"/consultation/[id]">["params"] }) {
  await connection();
  const id = Number((await params).id);
  const session = getSession(id);
  if (!session) notFound();
  if (session.status !== "recording") redirect(`/sessions/${id}`);
  return <LiveConsultation session={session} initialUtterances={getUtterances(id)} recordedS={recordedSeconds(id)} />;
}

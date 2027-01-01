import { Info, Pill as PillIcon } from "lucide-react";
import Link from "next/link";
import { notFound, redirect } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";
import { DeleteButton } from "@/components/delete-button";
import { PrescriptionView } from "@/components/prescription-view";
import { SessionPlayer } from "@/components/session-player";
import { ButtonLink, linkBtn, PageHeader, PageSkeleton, Panel, StatusPill } from "@/components/ui";
import { getRxItems, getSession, getUtterances, recordedSeconds } from "@/lib/db";
import { duration, longDate, patientName, shortDate } from "@/lib/format";

export const metadata = { title: "Session" };

export default function SessionPage({ params }: PageProps<"/sessions/[id]">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <SessionDetail params={params} />
    </Suspense>
  );
}

async function SessionDetail({ params }: { params: PageProps<"/sessions/[id]">["params"] }) {
  await connection();
  const id = Number((await params).id);
  const session = getSession(id);
  if (!session) notFound();
  if (session.status === "recording") redirect(`/consultation/${id}`);
  const utterances = getUtterances(id);

  return (
    <>
      <PageHeader title={`Session · ${shortDate(session.created_at)} · ${patientName(session.patient)}`}>
        <StatusPill status={session.status} />
        {session.status === "draft" ? (
          <>
            {/* A draft is not checked yet: reviewing comes before printing. */}
            <ButtonLink href={`/print/${id}`} target="_blank" variant="secondary">
              Print draft
            </ButtonLink>
            <ButtonLink href={`/sessions/${id}/review`}>Review and save</ButtonLink>
          </>
        ) : (
          <ButtonLink href={`/print/${id}`} target="_blank">
            Print or save as PDF
          </ButtonLink>
        )}
      </PageHeader>

      <div className="grid gap-4 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div>
          <SessionPlayer sessionId={id} utterances={utterances} hasAudio={recordedSeconds(id) > 0} />
        </div>
        <div className="flex flex-col gap-4">
          <Panel
            title={session.status === "saved" ? "Saved prescription" : "Draft prescription"}
            icon={<PillIcon />}
            action={
              <Link href={`/sessions/${id}/review`} className={linkBtn}>
                Edit
              </Link>
            }
          >
            <PrescriptionView items={getRxItems(id)} />
          </Panel>
          <Panel title="Details" icon={<Info />}>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
              <dt className="text-ink-3">Started</dt>
              <dd>{longDate(session.created_at)}</dd>
              <dt className="text-ink-3">Duration</dt>
              <dd className="tabular-nums">{duration(session.duration_s)}</dd>
              <dt className="text-ink-3">Model</dt>
              <dd>{session.model || "—"}</dd>
              <dt className="text-ink-3">Lines</dt>
              <dd>
                {utterances.length} ({utterances.filter((u) => u.role === "Doctor").length} doctor)
              </dd>
            </dl>
            <div className="mt-3 flex flex-wrap gap-x-6">
              <a href={`/api/sessions/${id}/audio?download`} className={linkBtn}>
                Download audio (.wav)
              </a>
              <DeleteButton sessionId={id} />
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}

import { Pill as PillIcon } from "lucide-react";
import Link from "next/link";
import { notFound } from "next/navigation";
import { connection } from "next/server";
import { Suspense } from "react";
import { PrescriptionView } from "@/components/prescription-view";
import { ButtonLink, FlowSteps, linkBtn, PageSkeleton, Panel } from "@/components/ui";
import { getRxItems, getSession } from "@/lib/db";
import { patientName } from "@/lib/format";

export const metadata = { title: "Prescription saved" };

export default function SavedPage({ params }: PageProps<"/sessions/[id]/saved">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <Saved params={params} />
    </Suspense>
  );
}

async function Saved({ params }: { params: PageProps<"/sessions/[id]/saved">["params"] }) {
  await connection();
  const id = Number((await params).id);
  const session = getSession(id);
  if (!session) notFound();
  const items = getRxItems(id);

  return (
    <div className="mx-auto max-w-lg">
      <FlowSteps current={2} />
      <div className="flex flex-col items-center py-6 text-center">
        <div className="flex h-16 w-16 items-center justify-center rounded-full bg-ok text-white">
          <svg viewBox="0 0 24 24" className="h-8 w-8" fill="none" stroke="currentColor" strokeWidth={2.5} aria-hidden>
            <path d="M5 12.5l4.5 4.5L19 7.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <h1 className="mt-4 text-2xl font-semibold">Prescription saved</h1>
        <p className="mt-1 text-sm text-ink-3">
          For {patientName(session.patient)}. The transcript, audio and prescription are stored on this laptop.
        </p>
      </div>

      <Panel title="What was saved" icon={<PillIcon />}>
        <PrescriptionView items={items} />
      </Panel>

      <div className="mt-6 flex flex-col gap-2">
        <ButtonLink href={`/print/${id}`} target="_blank">
          Print or save as PDF
        </ButtonLink>
        <ButtonLink href="/consultation/new" variant="secondary">
          Start next consultation
        </ButtonLink>
        <div className="mt-1 flex justify-center gap-6">
          <Link href={`/sessions/${id}/review`} className={linkBtn}>
            Edit prescription
          </Link>
          <Link href="/" className={linkBtn}>
            Back to dashboard
          </Link>
        </div>
      </div>
    </div>
  );
}

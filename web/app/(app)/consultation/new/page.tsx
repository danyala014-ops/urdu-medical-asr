import { Mic, User } from "lucide-react";
import Link from "next/link";
import { connection } from "next/server";
import { Suspense } from "react";
import { startConsultation } from "@/app/actions";
import { AsrNotice } from "@/components/asr-notice";
import { MicSelect } from "@/components/mic-select";
import { SubmitButton } from "@/components/submit-button";
import { linkBtn, PageHeader, PageSkeleton, Panel, Switch } from "@/components/ui";
import { asrHealth } from "@/lib/asr";
import { getSettings, searchPatients } from "@/lib/db";
import { PatientPicker } from "@/components/patient-picker";
import { doctorRegistered } from "@/lib/sessions";

export const metadata = { title: "New consultation" };

export default function NewConsultationPage({ searchParams }: PageProps<"/consultation/new">) {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <NewConsultation searchParams={searchParams} />
    </Suspense>
  );
}

async function NewConsultation({ searchParams }: { searchParams: PageProps<"/consultation/new">["searchParams"] }) {
  await connection();
  const pid = Number((await searchParams).patient) || 0;
  const preselected = pid ? (searchPatients(String(pid), 1).find((p) => p.id === pid) ?? null) : null;
  const registered = doctorRegistered();
  const { labels } = getSettings();
  const health = await asrHealth();

  return (
    <div className="mx-auto max-w-lg">
      <PageHeader title="New consultation" subtitle="Recording starts as soon as you press Start." />
      <div className="mb-4">
        <AsrNotice health={health} />
      </div>
      <form action={startConsultation} className="space-y-4">
        <Panel title="Patient" icon={<User />}>
          <PatientPicker initial={preselected} />
        </Panel>

        <Panel title="Recording" icon={<Mic />}>
          <div className="space-y-3">
            <div>
              <label htmlFor="mic" className="mb-1.5 block text-sm">
                Microphone
              </label>
              <MicSelect id="mic" />
            </div>
            <Switch
              name="labels"
              label="Label lines as Doctor / Patient"
              defaultChecked={labels && registered}
              disabled={!registered}
              hint={
                registered ? (
                  "Recommended: the prescription is then taken from your lines only."
                ) : (
                  <>
                    Needs your voice first.{" "}
                    <Link href="/register" className="underline underline-offset-2">
                      Register it (30 s)
                    </Link>
                  </>
                )
              }
            />
          </div>
        </Panel>

        <p className="text-xs text-ink-3">Everything is processed on this laptop. Audio never leaves it.</p>
        <SubmitButton disabled={!health.ok} pendingText="Starting…" className="w-full">
          Start consultation
        </SubmitButton>
        <div className="text-center">
          <Link href="/" className={linkBtn}>
            Cancel
          </Link>
        </div>
      </form>
    </div>
  );
}

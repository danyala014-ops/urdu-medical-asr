import { AudioLines, Mic, Printer } from "lucide-react";
import { connection } from "next/server";
import { Suspense } from "react";
import { saveSettingsAction } from "@/app/actions";
import { MicSelect } from "@/components/mic-select";
import { SubmitButton } from "@/components/submit-button";
import { ButtonLink, Notice, PageHeader, PageSkeleton, Panel, Pill, Switch } from "@/components/ui";
import { asrHealth } from "@/lib/asr";
import { DATA_DIR, getSettings } from "@/lib/db";
import { doctorRegistered } from "@/lib/sessions";

export const metadata = { title: "Settings" };

export default function SettingsPage({ searchParams }: PageProps<"/settings">) {
  return (
    <>
      <PageHeader title="Settings" subtitle="Your voice, the microphone, and what the printed slip says." />
      <Suspense fallback={<PageSkeleton />}>
        <SettingsForm searchParams={searchParams} />
      </Suspense>
    </>
  );
}

async function SettingsForm({ searchParams }: { searchParams: PageProps<"/settings">["searchParams"] }) {
  await connection();
  const saved = (await searchParams).saved === "1";
  const settings = getSettings();
  const registered = doctorRegistered();
  const health = await asrHealth();
  const field = "h-11 w-full rounded-lg border border-line bg-surface px-3 text-sm";

  return (
    <form action={saveSettingsAction} className="max-w-2xl space-y-4">
      {saved && <Notice tone="ok" title="Settings saved." />}
      <Panel title="Doctor voice" icon={<AudioLines />}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-ink-2">
            {registered ? "Voiceprint is stored only on this laptop." : "Not registered: lines will not be labelled Doctor / Patient."}
          </p>
          <div className="flex items-center gap-2">
            {registered && <Pill dark>Registered</Pill>}
            <ButtonLink href="/register" variant="secondary">
              {registered ? "Register again" : "Register now"}
            </ButtonLink>
          </div>
        </div>
      </Panel>

      <Panel title="Recording" icon={<Mic />}>
        <div className="space-y-3">
          <Switch
            name="labels"
            label="Label lines as Doctor / Patient"
            hint={registered ? "Recommended. Used for every new consultation." : "Register your voice above to use this."}
            defaultChecked={settings.labels}
            disabled={!registered}
          />
          <div>
            <span className="mb-1.5 block text-sm">Microphone</span>
            <MicSelect />
            <p className="mt-1 text-xs text-ink-3">Saved right away on this browser.</p>
          </div>
        </div>
      </Panel>

      <Panel title="Printed prescription slip" icon={<Printer />}>
        <div className="grid gap-3 sm:grid-cols-2">
          <label>
            <span className="mb-1.5 block text-sm">Doctor&apos;s name</span>
            <input name="doctor_name" defaultValue={settings.doctor_name} placeholder="e.g. Dr. Ayesha Khan" className={field} />
          </label>
          <label>
            <span className="mb-1.5 block text-sm">Qualification / title</span>
            <input name="doctor_title" defaultValue={settings.doctor_title} placeholder="e.g. MBBS, Medical Officer, PMDC 12345" className={field} />
          </label>
          <label className="sm:col-span-2">
            <span className="mb-1.5 block text-sm">Clinic or hospital name (top of the slip)</span>
            <input name="clinic" defaultValue={settings.clinic} placeholder="e.g. City Heart Clinic, Lahore" className={field} />
          </label>
          <label className="sm:col-span-2">
            <span className="mb-1.5 block text-sm">Footer (bottom of the slip)</span>
            <input name="clinic_footer" defaultValue={settings.clinic_footer} placeholder="Address · phone · timings" className={field} />
          </label>
        </div>
      </Panel>

      <details className="group rounded-xl border border-line bg-surface">
        <summary className="flex min-h-12 cursor-pointer items-center justify-between px-4 text-sm font-semibold md:px-5">
          About this installation
          <span className="text-ink-3 transition-transform group-open:rotate-180" aria-hidden>
            ⌄
          </span>
        </summary>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 px-4 pb-4 text-sm md:px-5">
          <dt className="text-ink-3">Speech model</dt>
          <dd>{health.ok ? `${health.model} · int8 · runs offline` : "not running (start medquill/app/server.py)"}</dd>
          <dt className="text-ink-3">Data folder</dt>
          <dd className="break-all">{DATA_DIR}</dd>
        </dl>
      </details>

      <div className="flex justify-end">
        <SubmitButton pendingText="Saving…" className="w-full sm:w-auto">
          Save settings
        </SubmitButton>
      </div>
    </form>
  );
}

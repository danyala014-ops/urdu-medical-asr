import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import type { Role, SessionStatus } from "@/lib/types";

// Buttons are at least 44 px tall (comfortable touch target). One primary button per section.
const base =
  "inline-flex items-center justify-center gap-2 rounded-lg px-5 h-11 text-sm font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink";
export const btn = {
  primary: `${base} bg-accent text-accent-ink hover:bg-black/80`,
  secondary: `${base} border border-line bg-surface text-ink hover:border-ink-3 hover:bg-muted`,
  ghost: `${base} text-ink-2 hover:bg-muted hover:text-ink`,
  danger: `${base} border border-rec/40 text-rec hover:bg-rec/5`,
};

/** Text-style action with a 40 px hit area (for secondary actions inside panels). */
export const linkBtn =
  "inline-flex min-h-10 items-center rounded-md px-2 -mx-2 text-sm text-ink-2 underline underline-offset-4 hover:text-ink";

export function ButtonLink({
  variant = "primary",
  className = "",
  ...props
}: ComponentProps<typeof Link> & { variant?: keyof typeof btn }) {
  return <Link className={`${btn[variant]} ${className}`} {...props} />;
}

/** A group of related content. Spacing does most of the grouping; the border is kept light. */
export function Panel({
  title,
  children,
  className = "",
  action,
}: {
  title?: ReactNode;
  children: ReactNode;
  className?: string;
  action?: ReactNode;
}) {
  return (
    <section className={`rounded-xl border border-line bg-surface p-4 md:p-5 ${className}`}>
      {(title || action) && (
        <div className="mb-3 flex min-h-8 items-center justify-between gap-2">
          {title && <h2 className="text-sm font-semibold">{title}</h2>}
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function Pill({ children, dark = false, className = "" }: { children: ReactNode; dark?: boolean; className?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs whitespace-nowrap ${
        dark ? "border-ink bg-ink text-white" : "border-line bg-surface text-ink-2"
      } ${className}`}
    >
      {children}
    </span>
  );
}

export function RoleBadge({ role }: { role: Role | null }) {
  if (!role) return null;
  return <Pill dark={role === "Doctor"}>{role === "?" ? "Unclear" : role}</Pill>;
}

const STATUS = {
  recording: { label: "Not finished", tone: "border-warn/40 bg-warn/10 text-warn" },
  draft: { label: "Needs review", tone: "border-warn/40 bg-warn/10 text-warn" },
  saved: { label: "Saved", tone: "border-ok/30 bg-ok/10 text-ok" },
};

export function StatusPill({ status }: { status: SessionStatus }) {
  const s = STATUS[status];
  return <span className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs whitespace-nowrap ${s.tone}`}>{s.label}</span>;
}

export function PageHeader({ title, subtitle, children }: { title: ReactNode; subtitle?: ReactNode; children?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0">
        <h1 className="text-xl font-semibold tracking-tight md:text-2xl">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-ink-3">{subtitle}</p>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </header>
  );
}

/** Banner for something the user should know or fix, with the fix in plain words. */
export function Notice({
  tone = "warn",
  title,
  children,
  action,
}: {
  tone?: "warn" | "error" | "ok" | "info";
  title: ReactNode;
  children?: ReactNode;
  action?: ReactNode;
}) {
  const tones = {
    warn: "border-warn/30 bg-warn/5",
    error: "border-rec/30 bg-rec/5",
    ok: "border-ok/30 bg-ok/5",
    info: "border-line bg-surface",
  };
  const titleTone = { warn: "text-warn", error: "text-rec", ok: "text-ok", info: "text-ink" };
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border p-4 ${tones[tone]}`}>
      <div className="min-w-0">
        <p className={`text-sm font-semibold ${titleTone[tone]}`}>{title}</p>
        {children && <div className="mt-1 text-sm text-ink-2">{children}</div>}
      </div>
      {action}
    </div>
  );
}

/** The consultation flow, so the doctor always sees where they are and what is left. */
const STEPS = ["Consultation", "Review", "Saved"];
export function FlowSteps({ current, className = "mb-5" }: { current: 0 | 1 | 2; className?: string }) {
  return (
    <ol className={`flex items-center gap-2 text-xs ${className}`} aria-label="Progress">
      {STEPS.map((s, i) => (
        <li key={s} className="flex items-center gap-2" aria-current={i === current ? "step" : undefined}>
          <span
            className={`flex h-6 w-6 items-center justify-center rounded-full text-[11px] font-semibold ${
              i < current ? "bg-ok text-white" : i === current ? "bg-ink text-white" : "border border-line text-ink-3"
            }`}
          >
            {i < current ? "✓" : i + 1}
          </span>
          <span className={i === current ? "font-semibold text-ink" : i < current ? "text-ink-2" : "text-ink-3"}>{s}</span>
          {i < STEPS.length - 1 && <span className="mx-1 h-px w-6 bg-line sm:w-10" aria-hidden />}
        </li>
      ))}
    </ol>
  );
}

/** On/off switch built on a checkbox, so it works in plain forms. */
export function Switch({
  name,
  label,
  hint,
  defaultChecked,
  disabled,
}: {
  name: string;
  label: ReactNode;
  hint?: ReactNode;
  defaultChecked?: boolean;
  disabled?: boolean;
}) {
  return (
    <label className={`flex min-h-11 items-center justify-between gap-4 ${disabled ? "opacity-60" : "cursor-pointer"}`}>
      <span className="min-w-0">
        <span className="block text-sm">{label}</span>
        {hint && <span className="mt-0.5 block text-xs text-ink-3">{hint}</span>}
      </span>
      <span className="relative inline-flex shrink-0">
        <input type="checkbox" name={name} defaultChecked={defaultChecked} disabled={disabled} className="peer sr-only" />
        {/* a disabled checkbox is not submitted: keep its value */}
        {disabled && defaultChecked && <input type="hidden" name={name} value="on" />}
        <span className="h-7 w-12 rounded-full bg-line transition-colors peer-checked:bg-ink peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ink" />
        <span className="absolute left-1 top-1 h-5 w-5 rounded-full bg-white shadow transition-transform peer-checked:translate-x-5" />
      </span>
    </label>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-lg bg-muted ${className}`} />;
}

export function PageSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-8 w-56" />
      <Skeleton className="h-28" />
      <Skeleton className="h-64" />
    </div>
  );
}

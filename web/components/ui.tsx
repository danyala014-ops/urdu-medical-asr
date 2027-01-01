import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import type { Role, SessionStatus } from "@/lib/types";

// Buttons are at least 44 px tall (comfortable touch target). One primary button per section.
const base =
  "inline-flex items-center justify-center gap-2 rounded-xl px-5 h-11 text-sm font-medium transition-all duration-150 active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed disabled:active:scale-100 whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent [&_svg]:size-4 [&_svg]:shrink-0";
export const btn = {
  primary: `${base} bg-accent text-accent-ink shadow-brand hover:bg-accent-hover`,
  secondary: `${base} border border-line bg-surface text-ink shadow-card hover:border-ink-3/40 hover:bg-muted`,
  ghost: `${base} text-ink-2 hover:bg-muted hover:text-ink`,
  danger: `${base} border border-rec/30 bg-surface text-rec hover:bg-rec/5`,
};

/** Text-style action with a 44 px hit area (for secondary actions inside panels). */
export const linkBtn =
  "inline-flex min-h-11 min-w-11 items-center gap-1 rounded-md px-2 -mx-2 text-sm font-medium text-accent hover:text-accent-hover [&_svg]:size-4";

/** Shared look of a text field (patient forms, search boxes, selects). */
export const field =
  "h-11 w-full rounded-xl border border-line bg-surface px-3.5 text-sm shadow-card placeholder:text-ink-3";

export function ButtonLink({
  variant = "primary",
  className = "",
  ...props
}: ComponentProps<typeof Link> & { variant?: keyof typeof btn }) {
  return <Link className={`${btn[variant]} ${className}`} {...props} />;
}

/** A card: white, softly raised, with an optional icon + title row. */
export function Panel({
  title,
  children,
  className = "",
  action,
  icon,
}: {
  title?: ReactNode;
  children: ReactNode;
  className?: string;
  action?: ReactNode;
  icon?: ReactNode;
}) {
  return (
    <section className={`rounded-2xl border border-line/80 bg-surface p-4 shadow-card md:p-5 ${className}`}>
      {(title || action) && (
        <div className="mb-4 flex min-h-8 items-center justify-between gap-2">
          {title && (
            <h2 className="flex items-center gap-2.5 text-[15px] font-semibold tracking-tight">
              {icon && <IconTile>{icon}</IconTile>}
              {title}
            </h2>
          )}
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

/** Small tinted square holding an icon (card titles, stat cards). */
export function IconTile({ children, tone = "accent" }: { children: ReactNode; tone?: "accent" | "warn" | "ok" | "ink" }) {
  const tones = {
    accent: "bg-accent-soft text-accent",
    warn: "bg-warn/10 text-warn",
    ok: "bg-ok/10 text-ok",
    ink: "bg-muted text-ink-2",
  };
  return <span className={`inline-flex size-8 shrink-0 items-center justify-center rounded-lg ${tones[tone]} [&_svg]:size-4`}>{children}</span>;
}

export function Pill({ children, dark = false, className = "" }: { children: ReactNode; dark?: boolean; className?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium whitespace-nowrap ${
        dark ? "bg-accent text-white" : "bg-muted text-ink-2 ring-1 ring-inset ring-line"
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
  recording: { label: "Not finished", tone: "bg-warn/10 text-warn ring-warn/20", dot: "bg-warn" },
  draft: { label: "Needs review", tone: "bg-warn/10 text-warn ring-warn/20", dot: "bg-warn" },
  saved: { label: "Saved", tone: "bg-ok/10 text-ok ring-ok/20", dot: "bg-ok" },
};

export function StatusPill({ status }: { status: SessionStatus }) {
  const s = STATUS[status];
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium whitespace-nowrap ring-1 ring-inset ${s.tone}`}>
      <span className={`size-1.5 rounded-full ${s.dot}`} aria-hidden />
      {s.label}
    </span>
  );
}

export function PageHeader({ title, subtitle, children }: { title: ReactNode; subtitle?: ReactNode; children?: ReactNode }) {
  return (
    <header className="animate-in mb-6 flex flex-wrap items-end justify-between gap-3 md:mb-8">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight md:text-[28px]">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-ink-2">{subtitle}</p>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </header>
  );
}

/** Round initials badge for a person. */
export function Avatar({ name, className = "" }: { name: string; className?: string }) {
  const clean = name.trim();
  const initials = clean
    ? clean
        .split(/\s+/)
        .slice(0, 2)
        .map((w) => w[0])
        .join("")
        .toUpperCase()
    : "?";
  // A stable soft colour per name, so the same patient always looks the same.
  const hues = [
    "bg-teal-100 text-teal-800",
    "bg-sky-100 text-sky-800",
    "bg-violet-100 text-violet-800",
    "bg-amber-100 text-amber-800",
    "bg-rose-100 text-rose-800",
    "bg-emerald-100 text-emerald-800",
  ];
  const h = [...clean.toLowerCase()].reduce((n, c) => n + c.charCodeAt(0), 0) % hues.length;
  return (
    <span
      className={`inline-flex size-10 shrink-0 items-center justify-center rounded-full text-sm font-semibold ${clean ? hues[h] : "bg-muted text-ink-3"} ${className}`}
      aria-hidden
    >
      {initials}
    </span>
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
    warn: "border-warn/25 bg-warn/[0.06]",
    error: "border-rec/25 bg-rec/[0.06]",
    ok: "border-ok/25 bg-ok/[0.06]",
    info: "border-accent/20 bg-accent-soft/60",
  };
  const bar = { warn: "bg-warn", error: "bg-rec", ok: "bg-ok", info: "bg-accent" };
  const titleTone = { warn: "text-warn", error: "text-rec", ok: "text-ok", info: "text-ink" };
  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={`animate-in relative flex flex-wrap items-center justify-between gap-3 overflow-hidden rounded-2xl border p-4 pl-5 ${tones[tone]}`}
    >
      <span className={`absolute inset-y-0 left-0 w-1 ${bar[tone]}`} aria-hidden />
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
            className={`flex size-6 items-center justify-center rounded-full text-[11px] font-semibold ${
              i < current
                ? "bg-accent text-white"
                : i === current
                  ? "bg-accent-soft text-accent ring-2 ring-accent"
                  : "bg-surface text-ink-3 ring-1 ring-line"
            }`}
          >
            {i < current ? "✓" : i + 1}
          </span>
          <span className={i === current ? "font-semibold text-ink" : i < current ? "text-ink-2" : "text-ink-3"}>{s}</span>
          {i < STEPS.length - 1 && (
            <span className={`mx-1 h-0.5 w-6 rounded-full sm:w-10 ${i < current ? "bg-accent" : "bg-line"}`} aria-hidden />
          )}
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
        <span className="block text-sm font-medium">{label}</span>
        {hint && <span className="mt-0.5 block text-xs text-ink-3">{hint}</span>}
      </span>
      <span className="relative inline-flex shrink-0">
        <input type="checkbox" name={name} defaultChecked={defaultChecked} disabled={disabled} className="peer sr-only" />
        {/* a disabled checkbox is not submitted: keep its value */}
        {disabled && defaultChecked && <input type="hidden" name={name} value="on" />}
        <span className="h-7 w-12 rounded-full bg-line transition-colors peer-checked:bg-accent peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent" />
        <span className="absolute left-1 top-1 size-5 rounded-full bg-white shadow-sm transition-transform peer-checked:translate-x-5" />
      </span>
    </label>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`animate-pulse rounded-xl bg-line/60 ${className}`} />;
}

export function PageSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-9 w-56" />
      <Skeleton className="h-28 rounded-2xl" />
      <Skeleton className="h-64 rounded-2xl" />
    </div>
  );
}

/** Friendly empty state for lists. */
export function EmptyState({ icon, title, children }: { icon: ReactNode; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center rounded-2xl border border-dashed border-line bg-surface/60 px-6 py-12 text-center">
      <span className="mb-3 inline-flex size-12 items-center justify-center rounded-2xl bg-accent-soft text-accent [&_svg]:size-6">{icon}</span>
      <p className="text-sm font-semibold">{title}</p>
      {children && <div className="mt-1 max-w-sm text-sm text-ink-3">{children}</div>}
    </div>
  );
}

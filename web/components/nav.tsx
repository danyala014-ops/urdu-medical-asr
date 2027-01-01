"use client";

import { Feather, History, LayoutDashboard, Mic, Settings, Users } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import type { AsrHealth } from "@/lib/types";

const LINKS = [
  { href: "/", label: "Dashboard", mobile: "Home", icon: LayoutDashboard },
  { href: "/patients", label: "Patients", mobile: "Patients", icon: Users },
  { href: "/sessions", label: "Sessions", mobile: "History", icon: History },
  { href: "/settings", label: "Settings", mobile: "Settings", icon: Settings },
];

/** Brand mark: a quill on a teal tile, plus the name. */
export function Logo({ small = false }: { small?: boolean }) {
  return (
    <>
      <span
        className={`inline-flex items-center justify-center rounded-xl bg-gradient-to-br from-teal-500 to-teal-700 text-white shadow-brand ${
          small ? "size-8" : "size-9"
        }`}
      >
        <Feather className={small ? "size-4" : "size-[18px]"} strokeWidth={2.25} />
      </span>
      <span className="leading-tight">
        <span className={`block font-semibold tracking-tight ${small ? "text-[15px]" : "text-base"}`}>MedQuill</span>
        {!small && <span className="block text-[11px] text-ink-3">Urdu · English medical scribe</span>}
      </span>
    </>
  );
}

export function NewConsultationLink() {
  return (
    <Link
      href="/consultation/new"
      className="flex h-11 items-center justify-center gap-2 rounded-xl bg-accent text-sm font-medium text-white shadow-brand transition-colors hover:bg-accent-hover"
    >
      <Mic className="size-4" />
      New consultation
    </Link>
  );
}

function useActive() {
  const path = usePathname();
  return (href: string) => (href === "/" ? path === "/" : path.startsWith(href));
}

export function SideNav() {
  return <SideNavLinks active={useActive()} />;
}

/** Without the active highlight: shown until the current path is known. */
export function SideNavLinks({ active = () => false }: { active?: (href: string) => boolean }) {
  return (
    <nav className="flex flex-col gap-0.5">
      {LINKS.map((l) => {
        const on = active(l.href);
        return (
          <Link
            key={l.href}
            href={l.href}
            aria-current={on ? "page" : undefined}
            className={`group flex min-h-11 items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors ${
              on ? "bg-accent-soft font-semibold text-accent" : "text-ink-2 hover:bg-muted hover:text-ink"
            }`}
          >
            <l.icon className={`size-[18px] ${on ? "text-accent" : "text-ink-3 group-hover:text-ink-2"}`} />
            {l.label}
          </Link>
        );
      })}
    </nav>
  );
}

export function BottomNav() {
  const active = useActive();
  const path = usePathname();
  // A live consultation needs the whole screen (and shouldn't be left by accident).
  if (/^\/consultation\/\d+/.test(path)) return null;
  return (
    <nav className="fixed inset-x-0 bottom-0 z-20 border-t border-line bg-surface/90 px-2 pb-[env(safe-area-inset-bottom)] backdrop-blur-md md:hidden">
      <div className="mx-auto flex max-w-md justify-around py-1.5">
        {LINKS.map((l) => {
          const on = active(l.href);
          return (
            <Link
              key={l.href}
              href={l.href}
              aria-current={on ? "page" : undefined}
              className={`flex min-w-16 flex-col items-center gap-0.5 rounded-xl px-3 py-1.5 text-[11px] ${on ? "font-semibold text-accent" : "text-ink-3"}`}
            >
              <l.icon className="size-5" strokeWidth={on ? 2.25 : 1.75} />
              {l.mobile}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}

/** Speech server status: polled so the doctor sees at once if the model is not running. */
export function useAsrHealth(intervalMs = 10000) {
  const [health, setHealth] = useState<AsrHealth | null>(null);
  useEffect(() => {
    let alive = true;
    const check = () =>
      fetch("/api/asr/health")
        .then((r) => r.json())
        .catch(() => ({ ok: false, error: "The app server is not reachable." }))
        .then((h) => alive && setHealth(h));
    check();
    const t = setInterval(check, intervalMs);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [intervalMs]);
  return health;
}

export function ServerStatus({ compact = false }: { compact?: boolean }) {
  const health = useAsrHealth();
  const ok = health?.ok;
  const dot = (
    <span className="relative flex size-2">
      {ok && <span className="absolute inline-flex size-full animate-ping rounded-full bg-ok opacity-40" />}
      <span className={`relative inline-flex size-2 rounded-full ${health == null ? "bg-ink-3" : ok ? "bg-ok" : "bg-rec"}`} />
    </span>
  );
  const text = health == null ? "Checking model…" : ok ? `${health.model} ready` : "Speech server stopped";
  if (compact) {
    return (
      <div className="flex items-center gap-2 rounded-full bg-muted px-2.5 py-1 text-xs text-ink-2" title={health?.error}>
        {dot}
        {text}
      </div>
    );
  }
  return (
    <div className="rounded-xl border border-line bg-muted/60 p-3" title={health?.error}>
      <div className="flex items-center gap-2 text-xs font-medium text-ink">
        {dot}
        {text}
      </div>
      <p className="mt-1 text-[11px] leading-snug text-ink-3">
        {ok ? "Runs offline. Audio never leaves this laptop." : health == null ? "Connecting to the speech server…" : "Start it with ./app.sh"}
      </p>
    </div>
  );
}

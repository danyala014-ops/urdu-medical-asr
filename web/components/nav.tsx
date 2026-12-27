"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import type { AsrHealth } from "@/lib/types";

const LINKS = [
  { href: "/", label: "Dashboard", mobile: "Home" },
  { href: "/patients", label: "Patients", mobile: "Patients" },
  { href: "/sessions", label: "Sessions", mobile: "History" },
  { href: "/settings", label: "Settings", mobile: "Settings" },
];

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
    <nav className="flex flex-col gap-1">
      {LINKS.map((l) => (
        <Link
          key={l.href}
          href={l.href}
          className={`rounded-lg px-3 py-2 text-sm ${active(l.href) ? "bg-ink text-white" : "text-ink-2 hover:bg-black/5"}`}
        >
          {l.label}
        </Link>
      ))}
    </nav>
  );
}

export function BottomNav() {
  const active = useActive();
  const path = usePathname();
  // A live consultation needs the whole screen (and shouldn't be left by accident).
  if (/^\/consultation\/\d+/.test(path)) return null;
  return (
    <nav className="fixed inset-x-0 bottom-0 z-20 border-t border-line bg-surface/95 px-4 pb-[env(safe-area-inset-bottom)] backdrop-blur md:hidden">
      <div className="mx-auto flex max-w-md justify-around py-2">
        {LINKS.map((l) => (
          <Link
            key={l.href}
            href={l.href}
            className={`rounded-lg px-4 py-2 text-sm ${active(l.href) ? "font-semibold text-ink" : "text-ink-3"}`}
          >
            {l.mobile}
          </Link>
        ))}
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

export function ServerStatus() {
  const health = useAsrHealth();
  const ok = health?.ok;
  return (
    <div className="flex items-center gap-2 text-xs text-ink-2" title={health?.error}>
      <span className={`h-2 w-2 rounded-full ${health == null ? "bg-ink-3" : ok ? "bg-ok" : "bg-rec"}`} />
      {health == null ? "Checking model…" : ok ? `Offline · ${health.model} ready` : "Speech server stopped"}
    </div>
  );
}

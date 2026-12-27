"use client";

import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, useTransition } from "react";
import { Spinner } from "./submit-button";

/** Filters the list as you type (no Enter needed). */
export function SearchBox({ initial, placeholder }: { initial: string; placeholder: string }) {
  const router = useRouter();
  const path = usePathname();
  const [value, setValue] = useState(initial);
  const [pending, startTransition] = useTransition();

  useEffect(() => {
    if (value === initial) return;
    const t = setTimeout(() => {
      const q = value.trim();
      startTransition(() => router.replace(q ? `${path}?q=${encodeURIComponent(q)}` : path, { scroll: false }));
    }, 250);
    return () => clearTimeout(t);
  }, [value, initial, path, router]);

  return (
    <div className="relative">
      <input
        type="search"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
        className="h-11 w-full rounded-lg border border-line bg-surface px-3 pr-10 text-sm"
      />
      {pending && (
        <span className="absolute right-3 top-1/2 -translate-y-1/2 text-ink-3">
          <Spinner />
        </span>
      )}
    </div>
  );
}

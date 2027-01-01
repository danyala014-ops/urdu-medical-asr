"use client";

import { Search } from "lucide-react";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, useTransition } from "react";
import { Spinner } from "./submit-button";
import { field } from "./ui";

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
      <Search className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-ink-3" aria-hidden />
      <input
        type="search"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
        className={`${field} pl-10 pr-10`}
      />
      {pending && (
        <span className="absolute right-3 top-1/2 -translate-y-1/2 text-ink-3">
          <Spinner />
        </span>
      )}
    </div>
  );
}

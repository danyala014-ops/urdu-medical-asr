import { textDir } from "@/lib/format";
import { RX_SECTIONS } from "@/lib/rx";
import type { RxItem } from "@/lib/types";

/** Read-only prescription (session page, saved screen and PDF), in the order of RX_SECTIONS. */
export function PrescriptionView({ items }: { items: RxItem[] }) {
  const groups = RX_SECTIONS.map((sec) => ({
    ...sec,
    items: items.filter((i) => i.kind === sec.kind && i.included && i.name.trim()),
  })).filter((g) => g.items.length);

  if (!groups.length) return <p className="text-sm text-ink-3">Nothing was prescribed.</p>;
  return (
    <div className="space-y-4">
      {groups.map((g) => (
        <section key={g.kind} className="break-inside-avoid">
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-ink-3">{g.label}</h3>
          {g.layout === "chips" ? (
            <p className="text-sm">{g.items.map((i) => i.name).join(", ")}</p>
          ) : (
            <ul className="space-y-1">
              {g.items.map((i, n) => (
                <li key={n} className="flex gap-2 text-sm">
                  <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden />
                  <span dir={g.layout === "text" ? textDir(i.name) : "auto"} className={g.layout === "text" ? "urdu-input leading-relaxed" : ""}>
                    <span className={g.layout === "rows" ? "font-medium" : ""}>{i.name}</span>
                    {i.detail && <span className="text-ink-2"> · {i.detail}</span>}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      ))}
    </div>
  );
}

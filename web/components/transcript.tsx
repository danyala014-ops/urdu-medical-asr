import type { Utterance } from "@/lib/types";
import { Pill, RoleBadge } from "./ui";

/** One transcript line: Doctor lines shaded (as in the wireframes), with the terms found in it. */
export function TranscriptLine({
  u,
  active = false,
  onClick,
  children,
}: {
  u: Pick<Utterance, "role" | "text" | "terms">;
  active?: boolean;
  onClick?: () => void;
  children?: React.ReactNode;
}) {
  const doctor = u.role === "Doctor";
  return (
    <div
      onClick={onClick}
      className={`rounded-xl border p-3 ${doctor ? "border-line bg-muted" : "border-line bg-surface"} ${
        active ? "ring-2 ring-ink" : ""
      } ${onClick ? "cursor-pointer hover:border-ink-3" : ""}`}
    >
      <div className="flex justify-end">
        <RoleBadge role={u.role} />
      </div>
      {children ?? (
        <p dir="auto" className="urdu text-[17px]">
          {u.text}
        </p>
      )}
      {u.terms.length > 0 && (
        <div className="mt-1 flex flex-wrap justify-end gap-1">
          {u.terms.map((t) => (
            <Pill key={t}>{t}</Pill>
          ))}
        </div>
      )}
    </div>
  );
}

import { textDir } from "@/lib/format";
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
      className={`relative rounded-xl border p-3 pl-4 transition-colors ${
        doctor ? "border-accent/20 bg-accent-soft/50" : "border-line bg-surface"
      } ${active ? "ring-2 ring-accent" : ""} ${onClick ? "cursor-pointer hover:border-accent/40" : ""}`}
    >
      {doctor && <span className="absolute inset-y-3 left-0 w-[3px] rounded-r-full bg-accent" aria-hidden />}
      <div className="flex justify-end">
        <RoleBadge role={u.role} />
      </div>
      {children ?? (
        <p dir={textDir(u.text)} className="urdu text-[17px]">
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

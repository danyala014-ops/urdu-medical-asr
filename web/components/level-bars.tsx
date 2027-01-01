/** Microphone level as a row of bars (most recent on the right). */
export function LevelBars({ levels, active, className = "h-14" }: { levels: number[]; active: boolean; className?: string }) {
  const bars = Array.from({ length: 28 }, (_, i) => levels[levels.length - 28 + i] ?? 0);
  return (
    <div className={`flex items-center justify-center gap-[3px] ${className}`} aria-hidden>
      {bars.map((v, i) => {
        const h = active ? Math.min(1, 0.12 + Math.sqrt(v) * 3) : 0.12;
        return (
          <span
            key={i}
            className={`w-[4px] rounded-full transition-[height] duration-150 ${active ? "bg-accent" : "bg-line"}`}
            style={{ height: `${Math.round(h * 100)}%` }}
          />
        );
      })}
    </div>
  );
}

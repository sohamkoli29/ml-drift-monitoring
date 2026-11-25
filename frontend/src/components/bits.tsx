// Small shared pieces: severity marks, notices, sections.
import type { ReactNode } from "react";
import type { Level } from "../api";

export const LEVEL_COLOR: Record<Level, string> = {
  none: "var(--color-flow)",
  medium: "var(--color-medium)",
  high: "var(--color-high)",
};
export const LEVEL_SOFT: Record<Level, string> = {
  none: "var(--color-flow-soft)",
  medium: "var(--color-medium-soft)",
  high: "var(--color-high-soft)",
};
// darker text tones so small labels on the soft fills pass WCAG AA (4.5:1)
export const LEVEL_TEXT: Record<Level, string> = {
  none: "#0a5a4f",
  medium: "#7a4d02",
  high: "#8f1c13",
};
export const LEVEL_WORD: Record<Level, string> = {
  none: "No drift",
  medium: "Medium drift",
  high: "High drift",
};

export function LevelTag({ level, short = false }: { level: Level; short?: boolean }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-semibold"
      style={{ background: LEVEL_SOFT[level], color: LEVEL_TEXT[level] }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ background: LEVEL_COLOR[level] }} />
      {short ? level : LEVEL_WORD[level]}
    </span>
  );
}

export function Notice({
  tone = "info",
  children,
}: {
  tone?: "info" | "error" | "empty";
  children: ReactNode;
}) {
  const style =
    tone === "error"
      ? "border-high bg-high-soft text-high"
      : tone === "empty"
        ? "border-rule bg-sheet text-ink-soft"
        : "border-live bg-live-soft text-ink";
  return (
    <div role={tone === "error" ? "alert" : undefined} className={`rounded-md border-l-4 px-4 py-3 text-sm ${style}`}>
      {children}
    </div>
  );
}

export function Section({
  title,
  intro,
  children,
  aside,
}: {
  title: string;
  intro?: ReactNode;
  children: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <section className="mt-10">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div className="max-w-[68ch]">
          <h2 className="text-xl font-semibold">{title}</h2>
          {intro && <p className="mt-1 text-sm text-ink-soft">{intro}</p>}
        </div>
        {aside}
      </div>
      {children}
    </section>
  );
}

export function Sheet({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`rounded-lg border border-rule bg-sheet p-4 sm:p-5 ${className}`}>{children}</div>
  );
}

import type { LoopEvent } from "../api";

const QUIET = new Set(["window_analysed"]);
const TONE: Record<string, string> = {
  retrain_triggered: "var(--color-medium)",
  drift_detected: "var(--color-medium)",
  promoted: "var(--color-flow)",
  verify_passed: "var(--color-flow)",
  kept: "var(--color-medium)",
  rolled_back: "var(--color-high)",
  rollback_failed: "var(--color-high)",
  demo_note: "var(--color-live)",
  reset: "var(--color-ink)",
};

export function Logbook({ events, limit = 14, includeWindows = false }: { events: LoopEvent[]; limit?: number; includeWindows?: boolean }) {
  const shown = events.filter((e) => includeWindows || !QUIET.has(e.type)).slice(-limit).reverse();
  if (!shown.length)
    return <p className="text-sm text-ink-soft">Nothing has happened yet. Start the guided demo to watch the loop work.</p>;
  return (
    <ol className="space-y-2.5">
      {shown.map((e) => (
        <li key={e.id} className="grid grid-cols-[4.6rem_1fr] gap-2 text-sm">
          <span className="pt-0.5 text-xs text-ink-soft">
            {new Date(e.ts * 1000).toLocaleTimeString("en-GB")}
          </span>
          <span className="border-l-[3px] pl-2.5" style={{ borderColor: TONE[e.type] ?? "var(--color-rule)" }}>
            {e.caption}
          </span>
        </li>
      ))}
    </ol>
  );
}

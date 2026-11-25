import { NavLink } from "react-router-dom";
import type { ReactNode } from "react";
import { useLive } from "../live";
import { Notice } from "./bits";

const NAV = [
  ["/", "Loop"],
  ["/explain", "How drift is measured"],
  ["/fixed", "How drift is fixed"],
  ["/decisions", "Decisions"],
  ["/models", "Models"],
  ["/traffic", "Traffic"],
  ["/results", "Results"],
] as const;

function Dot({ ok, label, title }: { ok: boolean; label: string; title: string }) {
  return (
    <span className="inline-flex items-center gap-1.5" title={title}>
      <span
        className="h-2 w-2 rounded-full"
        style={{ background: ok ? "var(--color-flow)" : "var(--color-high)" }}
        aria-hidden
      />
      {label}
    </span>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const { status, connected, error } = useLive();
  const hb = status?.heartbeats;
  return (
    <div className="mx-auto max-w-[1240px] px-4 pb-16 sm:px-6">
      <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 pt-5 pb-4">
        <div className="flex items-baseline gap-3">
          <span className="text-2xl font-bold" style={{ fontVariationSettings: '"CASL" 0.6' }}>
            Drift loop
          </span>
          <span className="hidden text-sm text-ink-soft lg:inline">
            Monitoring and automated retraining with PSI, KS and Wasserstein
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-ink-soft">
          <span className="font-semibold text-ink">
            {status?.serving.ok ? `Serving v${status.serving.model_version}` : "Model offline"}
          </span>
          <Dot ok={!!hb?.monitor.alive} label="monitor" title={`Monitor heartbeat ${hb?.monitor.age_s ?? "–"} s ago`} />
          <Dot ok={!!hb?.retrain.alive} label="retraining" title={`Retrain worker heartbeat ${hb?.retrain.age_s ?? "–"} s ago`} />
          <Dot ok={connected} label="live" title={connected ? "Live updates connected" : "Live updates reconnecting; polling meanwhile"} />
        </div>
      </header>
      <nav aria-label="Main" className="mb-6 flex gap-1 overflow-x-auto border-b border-rule">
        {NAV.map(([to, label]) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `-mb-px whitespace-nowrap border-b-[3px] px-3 py-2 text-[0.95rem] ${
                isActive ? "border-ink font-semibold text-ink" : "border-transparent text-ink-soft hover:text-ink"
              }`
            }
          >
            {label}
          </NavLink>
        ))}
      </nav>
      {error && (
        <div className="mb-4">
          <Notice tone="error">
            {error} The page keeps retrying every 2 seconds.
          </Notice>
        </div>
      )}
      {status?.paused && (
        <div className="mb-4">
          <Notice>The workers are paused while a reset finishes.</Notice>
        </div>
      )}
      <main>{children}</main>
    </div>
  );
}

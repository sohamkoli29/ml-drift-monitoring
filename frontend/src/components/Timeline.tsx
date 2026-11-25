// Window strip, model-version lane and live F1 on one shared x-axis.
import { scaleLinear } from "d3-scale";
import { line as d3line } from "d3-shape";
import type { LoopEvent, WindowSummary } from "../api";
import { fmt } from "../api";
import { LEVEL_COLOR, LEVEL_SOFT, LEVEL_WORD } from "./bits";

// model versions never reuse the cobalt that means "live data"
const VERSION_COLORS = ["#7a8597", "#0f7b6c", "#7b4fc4", "#b5527a", "#3b7f2e", "#8a6a1f"];
export const versionColor = (v: string) => VERSION_COLORS[(Number(v) - 1 + VERSION_COLORS.length) % VERSION_COLORS.length];

export function Timeline({
  windows,
  events,
  selected,
  onSelect,
  showF1 = true,
}: {
  windows: WindowSummary[];
  events: LoopEvent[];
  selected?: number | null;
  onSelect?: (id: number) => void;
  showF1?: boolean;
}) {
  const n = Math.max(windows.length, 24);
  const W = 1200;
  const left = 70;
  const cell = (W - left - 10) / n;
  const x = (i: number) => left + i * cell;
  const f1Top = 92;
  const f1H = 120;
  const height = showF1 ? f1Top + f1H + 34 : 84;
  const f1s = windows.map((w) => w.f1).filter((v): v is number => v != null);
  const lo = Math.min(0.5, ...f1s) - 0.02;
  const hi = Math.max(0.75, ...f1s) + 0.02;
  const y = scaleLinear().domain([lo, hi]).range([f1Top + f1H, f1Top]);
  const onset = windows.find((w) => w.truth?.drift_active)?.id;
  const marks = events.filter((e) => ["promoted", "rolled_back", "kept"].includes(e.type) && e.window_id);
  const path = d3line<WindowSummary>()
    .defined((w) => w.f1 != null)
    .x((_, i) => x(i) + cell / 2)
    .y((w) => y(w.f1 as number))(windows);

  if (!windows.length) {
    return (
      <p className="rounded-md border border-dashed border-rule bg-sheet px-4 py-6 text-sm text-ink-soft">
        No windows yet. A window is analysed every 1,000 predictions; start the guided demo or
        send traffic to see the strip fill.
      </p>
    );
  }

  return (
    <div className="overflow-x-auto">
    <svg viewBox={`0 0 ${W} ${height}`} className="w-full min-w-[720px]" role={onSelect ? "group" : "img"} aria-label="Drift severity, serving model and live F1 for every window">
      <text x={0} y={22} fontSize={13} fill="var(--color-ink-soft)">Drift</text>
      <text x={0} y={60} fontSize={13} fill="var(--color-ink-soft)">Model</text>
      {windows.map((w, i) => {
        const v = w.model_versions[w.model_versions.length - 1];
        const isSel = selected === w.id;
        return (
          <g key={w.id}>
            <rect
              x={x(i) + 1}
              y={6}
              width={cell - 2}
              height={26}
              rx={3}
              fill={LEVEL_SOFT[w.severity]}
              stroke={isSel ? "var(--color-ink)" : LEVEL_COLOR[w.severity]}
              strokeWidth={isSel ? 2.5 : 1}
              style={{ cursor: onSelect ? "pointer" : undefined }}
              onClick={() => onSelect?.(w.id)}
              tabIndex={onSelect ? 0 : undefined}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSelect?.(w.id)}
              role={onSelect ? "button" : undefined}
              aria-label={`Window ${w.id}: ${LEVEL_WORD[w.severity]}, F1 ${fmt.f1(w.f1)}`}
            >
              <title>{`Window ${w.id}: ${LEVEL_WORD[w.severity]}. ${w.n_agreeing} of ${w.n_applicable || 3} methods agree. F1 ${fmt.f1(w.f1)}.`}</title>
            </rect>
            <rect x={x(i)} y={46} width={cell} height={20} fill={versionColor(v)} opacity={0.85} />
            {(i === 0 || windows[i - 1].model_versions.slice(-1)[0] !== v) && (
              <text x={x(i) + 4} y={60.5} fontSize={12} fontWeight={650} fill="white">
                v{v}
              </text>
            )}
          </g>
        );
      })}
      {marks.map((m) => {
        const i = windows.findIndex((w) => w.id === m.window_id);
        if (i < 0) return null;
        const cx = x(i) + cell;
        const color = m.type === "promoted" ? "var(--color-flow)" : m.type === "kept" ? "var(--color-medium)" : "var(--color-high)";
        return (
          <g key={m.id}>
            <line x1={cx} x2={cx} y1={40} y2={showF1 ? f1Top + f1H : 70} stroke={color} strokeWidth={1.5} strokeDasharray="3 3" />
            <circle cx={cx} cy={40} r={5} fill={color}>
              <title>{m.caption}</title>
            </circle>
          </g>
        );
      })}
      {showF1 && (
        <g>
          <text x={0} y={f1Top + 12} fontSize={13} fill="var(--color-ink-soft)">Live F1</text>
          {y.ticks(4).map((t) => (
            <g key={t}>
              <line x1={left} x2={W - 10} y1={y(t)} y2={y(t)} stroke="var(--color-rule)" strokeWidth={0.8} />
              <text x={left - 6} y={y(t) + 4} fontSize={11} textAnchor="end" fill="var(--color-ref)">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          {onset && (
            <g>
              <line
                x1={x(windows.findIndex((w) => w.id === onset))}
                x2={x(windows.findIndex((w) => w.id === onset))}
                y1={f1Top - 6}
                y2={f1Top + f1H}
                stroke="var(--color-high)"
                strokeWidth={1.5}
              />
              <text x={x(windows.findIndex((w) => w.id === onset)) + 5} y={f1Top + 2} fontSize={12} fill="var(--color-high)">
                drift injected here
              </text>
            </g>
          )}
          {path && <path d={path} fill="none" stroke="var(--color-live)" strokeWidth={2.2} />}
          {windows.map((w, i) =>
            w.f1 == null ? null : (
              <circle key={w.id} cx={x(i) + cell / 2} cy={y(w.f1)} r={selected === w.id ? 5 : 3} fill="var(--color-live)" />
            ),
          )}
          {windows.map((w, i) =>
            i % Math.ceil(n / 12) === 0 ? (
              <text key={w.id} x={x(i) + cell / 2} y={height - 8} fontSize={11} textAnchor="middle" fill="var(--color-ref)">
                {w.id}
              </text>
            ) : null,
          )}
        </g>
      )}
    </svg>
    </div>
  );
}

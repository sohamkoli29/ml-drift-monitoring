// Features x windows, each cell split into PSI | KS | W. Colour is score relative to the
// detector's own threshold; flagged cells get a dark outline. Updates every window.
import type { Detector, HeatGrid as Grid } from "../api";
import { DETECTOR_NAMES, fmt } from "../api";

const THRESHOLD_PSI = 0.1;

function shade(ratio: number): string {
  // 0 = calm paper, 1 = at threshold (amber), >= 2.5 = deep red
  if (ratio < 0.5) return "#e7ecef";
  if (ratio < 1) return "#efe2c4";
  if (ratio < 1.6) return "#e8b968";
  if (ratio < 2.5) return "#d9814f";
  return "#b42318";
}

function ratioOf(d: Detector, c: { score: number; threshold: number | null; flagged: boolean }) {
  if (d === "ks") {
    // KS flags on the p-value; show D relative to a typical drift-free D (~0.04)
    return c.flagged ? Math.max(1, c.score / 0.06) : c.score / 0.06;
  }
  const thr = c.threshold ?? (d === "psi" ? THRESHOLD_PSI : 0.1);
  return c.score / thr;
}

export function HeatGrid({
  grid,
  selectedWindow,
  selectedFeature,
  onPick,
}: {
  grid: Grid;
  selectedWindow: number | null;
  selectedFeature: string;
  onPick: (window: number, feature: string) => void;
}) {
  const cols = grid.windows;
  if (!cols.length) return <p className="text-sm text-ink-soft">The grid fills in as windows are analysed.</p>;
  const cellW = Math.max(16, Math.min(34, 980 / cols.length));
  const sub = cellW / 3;
  const rowH = 20;
  const left = 132;
  const W = left + cols.length * cellW + 8;
  const H = grid.features.length * rowH + 30;
  return (
    <div className="overflow-x-auto">
      <svg width={W} height={H} role="img" aria-label="Drift scores for every feature, detector and window">
        {grid.features.map((f, r) => (
          <text
            key={f}
            x={left - 8}
            y={r * rowH + 14}
            textAnchor="end"
            fontSize={12}
            fontWeight={f === selectedFeature ? 700 : 400}
            fill={f === selectedFeature ? "var(--color-ink)" : "var(--color-ink-soft)"}
          >
            {fmt.feature(f)}
          </text>
        ))}
        {cols.map((w, c) => (
          <g key={w.window_id} transform={`translate(${left + c * cellW},0)`}>
            {w.window_id === selectedWindow && (
              <rect x={-1} y={-1} width={cellW} height={grid.features.length * rowH + 2} fill="none" stroke="var(--color-live)" strokeWidth={2} />
            )}
            {grid.features.map((f, r) =>
              grid.detectors.map((d, k) => {
                const cell = w.cells[f]?.[d];
                const x = k * sub;
                const y = r * rowH + 2;
                if (!cell)
                  return <rect key={`${f}${d}`} x={x} y={y} width={sub - 0.5} height={rowH - 4} fill="var(--color-paper)" />;
                const ratio = ratioOf(d, cell);
                return (
                  <rect
                    key={`${f}${d}`}
                    x={x}
                    y={y}
                    width={sub - 0.5}
                    height={rowH - 4}
                    fill={shade(ratio)}
                    stroke={cell.flagged ? "var(--color-ink)" : "none"}
                    strokeWidth={cell.flagged ? 1.2 : 0}
                    style={{ cursor: "pointer" }}
                    onClick={() => onPick(w.window_id, f)}
                  >
                    <title>{`Window ${w.window_id}, ${fmt.feature(f)}, ${DETECTOR_NAMES[d]}: ${cell.score.toFixed(3)}${cell.flagged ? " (flagged)" : ""}`}</title>
                  </rect>
                );
              }),
            )}
            {(c % Math.ceil(cols.length / 15) === 0 || c === cols.length - 1) && (
              <text x={cellW / 2} y={H - 6} fontSize={11} textAnchor="middle" fill="var(--color-ref)">
                {w.window_id}
              </text>
            )}
          </g>
        ))}
      </svg>
      <p className="mt-2 text-xs text-ink-soft">
        Each cell holds three stripes: PSI, KS and Wasserstein. Darker means further past that
        method's own threshold; an outline means it flagged the feature. KS and Wasserstein stay
        blank on categorical features because they need numbers. Select a cell to explain it.
      </p>
    </div>
  );
}

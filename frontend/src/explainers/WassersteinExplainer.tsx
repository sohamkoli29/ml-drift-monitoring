// Wasserstein: two histograms, then the live "earth" moves to where the reference has it
// (20 blocks of 5% each, matched by quantile), then the cost is shown as the area between
// the two CDFs and compared with the per-feature threshold.
import { motion } from "framer-motion";
import { scaleLinear } from "d3-scale";
import { area as d3area } from "d3-shape";
import type { WassersteinPayload } from "../api";
import { fmt } from "../api";
import { usePhases } from "./usePhases";

export function WassersteinExplainer({ w, feature, animKey }: { w: WassersteinPayload; feature: string; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 4, 1300);
  const W = 760;
  const m = { l: 44, r: 20 };
  const histTop = 20;
  const histH = 130;
  const laneY = histTop + histH + 52;
  const diffTop = laneY + 44;
  const diffH = 70;
  const lo = w.edges[0];
  const hi = w.edges[w.edges.length - 1];
  const sx = scaleLinear().domain([lo, hi]).range([m.l, W - m.r]).clamp(true);
  const maxH = Math.max(...w.reference_hist, ...w.current_hist, 0.01);
  const hy = (v: number) => (v / maxH) * histH;
  const bw = (sx(w.edges[1]) - sx(w.edges[0])) * 0.92;
  const maxDiff = Math.max(...w.cdf_difference.map(Math.abs), 0.02);
  const dy = scaleLinear().domain([0, maxDiff]).range([diffTop + diffH, diffTop]);
  const area = d3area<number>()
    .x((_, i) => sx(w.grid[i]))
    .y0(diffTop + diffH)
    .y1((d) => dy(Math.abs(d)))(w.cdf_difference);
  const t = (dur: number, delay = 0) => ({ duration: reduce ? 0 : dur, delay: reduce ? 0 : delay, ease: "easeInOut" as const });
  const flagged = w.value > w.threshold;
  const barMax = Math.max(w.threshold * 2.5, w.value * 1.1);
  const bx = (v: number) => (Math.min(v, barMax) / barMax) * 460;
  const color = flagged ? "var(--color-high)" : "var(--color-flow)";
  const captions = [
    `Grey: where the reference rows sit along ${fmt.feature(feature)}. Blue outline: the live window.`,
    "Each blue block is 5% of the live rows. It moves to the matching 5% of the reference.",
    "Total moving distance is the shaded area between the two cumulative curves.",
    `Distance ${w.distance.toFixed(2)} ÷ reference spread ${w.reference_std.toFixed(2)} = ${w.value.toFixed(3)}; threshold ${w.threshold.toFixed(3)}.`,
  ];

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,760px)_minmax(220px,1fr)]">
      <div>
      <svg viewBox={`0 0 ${W} ${diffTop + diffH + 96}`} className="w-full" role="img"
          aria-label={`Wasserstein cost ${w.value.toFixed(3)} against threshold ${w.threshold.toFixed(3)}`}>
          <line x1={m.l} x2={W - m.r} y1={histTop + histH} y2={histTop + histH} stroke="var(--color-ink)" />
          {w.reference_hist.map((v, i) => (
            <rect key={`r${i}`} x={sx(w.edges[i])} width={bw} y={histTop + histH - hy(v)} height={hy(v)} fill="var(--color-ref)" opacity={0.55} />
          ))}
          {w.current_hist.map((v, i) => (
            <rect key={`c${i}`} x={sx(w.edges[i])} width={bw} y={histTop + histH - hy(v)} height={hy(v)} fill="none" stroke="var(--color-live)" strokeWidth={1.6} />
          ))}
          {sx.ticks(6).map((v) => (
            <text key={v} x={sx(v)} y={histTop + histH + 15} fontSize={11} textAnchor="middle" fill="var(--color-ref)">{v}</text>
          ))}
          {/* earth moving lane */}
          <text x={0} y={laneY - 14} fontSize={12} fill="var(--color-ink-soft)">Moving the live rows onto the reference</text>
          <line x1={m.l} x2={W - m.r} y1={laneY + 6} y2={laneY + 6} stroke="var(--color-rule)" />
          {w.moves.map((mv, i) => {
            const from = sx(mv.from);
            const to = sx(mv.to);
            const row = (i % 2) * 7;
            return (
              <g key={i}>
                <motion.line
                  x1={from}
                  x2={from}
                  y1={laneY + row + 3}
                  y2={laneY + row + 3}
                  stroke="var(--color-live)"
                  strokeOpacity={0.35}
                  strokeWidth={2}
                  initial={false}
                  animate={{ x2: phase >= 1 ? to : from }}
                  transition={t(1.1, i * 0.03)}
                />
                <motion.rect
                  y={laneY + row}
                  width={7}
                  height={6}
                  rx={1.5}
                  fill="var(--color-live)"
                  initial={false}
                  animate={{ x: (phase >= 1 ? to : from) - 3.5 }}
                  transition={t(1.1, i * 0.03)}
                />
              </g>
            );
          })}
          {/* cumulative difference profile */}
          <motion.g initial={false} animate={{ opacity: phase >= 2 ? 1 : 0 }} transition={t(0.6)}>
            <text x={0} y={diffTop - 8} fontSize={12} fill="var(--color-ink-soft)">|F_live − F_ref|: the shaded area is the distance</text>
            {area && <path d={area} fill="var(--color-live-soft)" stroke="var(--color-live)" strokeWidth={1.2} />}
            <line x1={m.l} x2={W - m.r} y1={diffTop + diffH} y2={diffTop + diffH} stroke="var(--color-ink)" />
          </motion.g>
          {/* cost vs threshold */}
          <motion.g initial={false} animate={{ opacity: phase >= 3 ? 1 : 0 }} transition={t(0.5)} transform={`translate(${m.l + 120},${diffTop + diffH + 36})`}>
            <text x={-120} y={12} fontSize={13} fontWeight={600} fill="var(--color-ink)">Cost</text>
            <rect x={0} y={2} width={460} height={12} rx={6} fill="var(--color-rule)" opacity={0.6} />
            <motion.rect x={0} y={2} height={12} rx={6} fill={color} initial={false} animate={{ width: phase >= 3 ? bx(w.value) : 0 }} transition={t(0.9)} />
            <line x1={bx(w.threshold)} x2={bx(w.threshold)} y1={-4} y2={20} stroke="var(--color-ink)" strokeWidth={1.5} />
            <text x={bx(w.threshold)} y={34} fontSize={11} textAnchor="middle" fill="var(--color-ink-soft)">threshold {w.threshold.toFixed(3)}</text>
            <text x={Math.min(bx(w.value) + 10, 470)} y={13} fontSize={16} fontWeight={700} fill={color}>{w.value.toFixed(3)}</text>
          </motion.g>
        </svg>
      </div>
      <div>
      <div className="mb-3 space-y-1">
        <p className="formula text-sm">cost = W₁(live, ref) ÷ std(ref) = ∫ |F_live − F_ref| dx ÷ std(ref)</p>
        <p className="text-xs text-ink-soft">threshold calibrated per feature on drift-free windows</p>
      </div>
      <div className="mt-3 space-y-3">
        <p className="min-h-16 text-[0.98rem]" aria-live="polite">{captions[phase]}</p>
        {!reduce && <button className="btn shrink-0" onClick={replay}>Replay</button>}
      </div>
      <p className="text-xs text-ink-soft">
        Dividing by the reference spread puts features in comparable units: a cost of 0.5 means
        the live rows sit, on average, half a standard deviation away.
      </p>
      </div>
    </div>
  );
}

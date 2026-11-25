// KS: draw both empirical CDFs, then grow the largest vertical gap and label it D;
// finally compare the p-value with alpha.
import { motion } from "framer-motion";
import { scaleLinear } from "d3-scale";
import type { KsPayload } from "../api";
import { fmt } from "../api";
import { usePhases } from "./usePhases";

function stepPath(xs: number[], ys: number[], sx: (v: number) => number, sy: (v: number) => number) {
  let d = `M${sx(xs[0])},${sy(0)}`;
  xs.forEach((_, i) => {
    d += ` V${sy(ys[i])}`;
    if (i < xs.length - 1) d += ` H${sx(xs[i + 1])}`;
  });
  return d + ` H${sx(xs[xs.length - 1]) + 10}`;
}

export function KsExplainer({ ks, feature, animKey }: { ks: KsPayload; feature: string; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 4, 1100);
  const W = 760;
  const H = 300;
  const m = { l: 44, r: 20, t: 16, b: 40 };
  const sx = scaleLinear().domain([ks.x[0], ks.x[ks.x.length - 1]]).range([m.l, W - m.r]);
  const sy = scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
  const t = (dur: number) => ({ duration: reduce ? 0 : dur, ease: "easeInOut" as const });
  const gx = sx(ks.x_at_d);
  const y1 = sy(ks.reference_at_d);
  const y2 = sy(ks.current_at_d);
  const flagged = ks.p_value < ks.alpha;
  const captions = [
    `Grey line: share of reference rows with ${fmt.feature(feature)} at or below each value.`,
    "Blue line: the same for the live window.",
    `D is the biggest vertical gap between the lines: ${ks.d.toFixed(3)} at ${fmt.feature(feature)} = ${ks.x_at_d.toFixed(1)}.`,
    flagged
      ? `p = ${fmt.p(ks.p_value)} is below α = ${ks.alpha.toFixed(3)}, so KS flags this feature.`
      : `p = ${fmt.p(ks.p_value)} is not below α = ${ks.alpha.toFixed(3)}, so KS does not flag it.`,
  ];

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,760px)_minmax(220px,1fr)]">
      <div>
      <svg viewBox={`0 0 ${W} ${H + 70}`} className="w-full" role="img" aria-label={`KS statistic D ${ks.d.toFixed(3)}, p ${fmt.p(ks.p_value)}`}>
          {sy.ticks(4).map((v) => (
            <g key={v}>
              <line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} stroke="var(--color-rule)" strokeWidth={0.8} />
              <text x={m.l - 6} y={sy(v) + 4} fontSize={11} textAnchor="end" fill="var(--color-ref)">{v}</text>
            </g>
          ))}
          {sx.ticks(6).map((v) => (
            <text key={v} x={sx(v)} y={H - m.b + 18} fontSize={11} textAnchor="middle" fill="var(--color-ref)">{v}</text>
          ))}
          <text x={(W + m.l) / 2} y={H - 4} fontSize={12} textAnchor="middle" fill="var(--color-ink-soft)">{fmt.feature(feature)}</text>
          <motion.path
            d={stepPath(ks.x, ks.reference_cdf, sx, sy)}
            fill="none"
            stroke="var(--color-ref)"
            strokeWidth={2.4}
          />
          <motion.path
            d={stepPath(ks.x, ks.current_cdf, sx, sy)}
            fill="none"
            stroke="var(--color-live)"
            strokeWidth={2.4}
            pathLength={1}
            strokeDasharray="1 1"
            initial={false}
            animate={{ strokeDashoffset: phase >= 1 ? 0 : 1 }}
            transition={t(1.1)}
          />
          <motion.line
            x1={gx}
            x2={gx}
            y1={y1}
            stroke={flagged ? "var(--color-high)" : "var(--color-ink)"}
            strokeWidth={3.5}
            initial={false}
            animate={{ y2: phase >= 2 ? y2 : y1 }}
            transition={t(0.8)}
          />
          <motion.g initial={false} animate={{ opacity: phase >= 2 ? 1 : 0 }} transition={t(0.4)}>
            <circle cx={gx} cy={y1} r={4.5} fill="var(--color-ref)" />
            <circle cx={gx} cy={y2} r={4.5} fill="var(--color-live)" />
            <text x={gx + (gx > W * 0.7 ? -12 : 12)} y={(y1 + y2) / 2 + 5} fontSize={17} fontWeight={700}
              textAnchor={gx > W * 0.7 ? "end" : "start"} fill={flagged ? "var(--color-high)" : "var(--color-ink)"}>
              D = {ks.d.toFixed(3)}
            </text>
          </motion.g>
          <motion.g initial={false} animate={{ opacity: phase >= 3 ? 1 : 0 }} transition={t(0.5)} transform={`translate(${m.l},${H + 26})`}>
            <text y={0} fontSize={13} fontWeight={600} fill="var(--color-ink)">p-value against α</text>
            <text y={22} fontSize={13} fill={flagged ? "var(--color-high)" : "var(--color-flow)"}>
              p = {fmt.p(ks.p_value)} {flagged ? "<" : "≥"} α = {ks.alpha.toFixed(3)}: {flagged ? "flagged" : "not flagged"}
            </text>
          </motion.g>
          <g transform={`translate(${W - 160}, ${H - m.b - 40})`}>
            <line x1={0} x2={16} y1={6} y2={6} stroke="var(--color-ref)" strokeWidth={2.4} />
            <text x={22} y={10} fontSize={12} fill="var(--color-ink)">reference</text>
            <line x1={0} x2={16} y1={24} y2={24} stroke="var(--color-live)" strokeWidth={2.4} />
            <text x={22} y={28} fontSize={12} fill="var(--color-ink)">live window</text>
          </g>
        </svg>
      </div>
      <div>
      <div className="mb-3 space-y-1">
        <p className="formula text-sm">D = max |F_live(x) − F_ref(x)|</p>
        <p className="text-xs text-ink-soft">α was calibrated on drift-free windows</p>
      </div>
      <div className="mt-3 space-y-3">
        <p className="min-h-16 text-[0.98rem]" aria-live="polite">{captions[phase]}</p>
        {!reduce && <button className="btn shrink-0" onClick={replay}>Replay</button>}
      </div>
      <p className="text-xs text-ink-soft">
        With 1,000 live rows against about 19,500 reference rows, KS notices even small shifts.
        Features with many repeated values (education number, capital gain) make its p-value
        approximate; the calibrated α absorbs that.
      </p>
      </div>
    </div>
  );
}

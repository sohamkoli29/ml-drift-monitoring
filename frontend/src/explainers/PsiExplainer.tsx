// PSI: the reference bins morph into the live bins, each bin's (q - p) ln(q / p) term
// appears, and the terms add up to the PSI number on a 0.10 / 0.25 gauge.
import { motion } from "framer-motion";
import type { PsiPayload } from "../api";
import { fmt } from "../api";
import { usePhases } from "./usePhases";

const MAX_BARS = 12;

interface BinView {
  label: string;
  p: number;
  q: number;
  term: number;
  combined?: number;
}

function binsToShow(psi: PsiPayload, categorical: boolean): BinView[] {
  const all: BinView[] = psi.labels.map((label, i) => ({
    label: label === "__OTHER__" ? "never seen" : label === "__MISSING__" ? "missing" : label,
    p: psi.reference[i],
    q: psi.current[i],
    term: psi.terms[i],
  }));
  if (!categorical || all.length <= MAX_BARS) return all;
  const other = all[all.length - 1];
  const rest = all.slice(0, -1).sort((a, b) => Math.max(b.p, b.q) - Math.max(a.p, a.q));
  const keep = rest.slice(0, MAX_BARS - 2);
  const merged = rest.slice(MAX_BARS - 2);
  const combo: BinView = {
    label: `${merged.length} others`,
    p: merged.reduce((s, b) => s + b.p, 0),
    q: merged.reduce((s, b) => s + b.q, 0),
    term: merged.reduce((s, b) => s + b.term, 0),
    combined: merged.length,
  };
  return [...keep, combo, other];
}

export function PsiExplainer({ psi, categorical, animKey }: { psi: PsiPayload; categorical: boolean; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 4, 1100);
  const bins = binsToShow(psi, categorical);
  const W = 760;
  const plotH = 170;
  const termH = 70;
  const left = 8;
  const bw = (W - left * 2) / bins.length;
  const maxShare = Math.max(...bins.map((b) => Math.max(b.p, b.q)), 0.01);
  const maxTerm = Math.max(...bins.map((b) => Math.abs(b.term)), 0.005);
  const h = (v: number) => (v / maxShare) * (plotH - 24);
  const termTop = plotH + 66;
  const t = (dur: number) => ({ duration: reduce ? 0 : dur, ease: "easeInOut" as const });
  const level = psi.value >= psi.levels.high ? "high" : psi.value >= psi.levels.medium ? "medium" : "none";
  const gaugeMax = Math.max(0.4, psi.value * 1.15);
  const gx = (v: number) => (Math.min(v, gaugeMax) / gaugeMax) * 520;
  const color = level === "high" ? "var(--color-high)" : level === "medium" ? "var(--color-medium)" : "var(--color-flow)";
  const captions = [
    "Grey bars: how the training (reference) data spreads over the bins.",
    "Blue bars: the same bins for the latest 1,000 live rows.",
    "Each bin adds (q − p) · ln(q / p). Bins whose share moved add the most.",
    `The terms add up to PSI = ${psi.value.toFixed(3)}.`,
  ];

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,760px)_minmax(220px,1fr)]">
      <div>
      <svg viewBox={`0 0 ${W} ${termTop + termH + 110}`} className="w-full" role="img"
          aria-label={`PSI ${psi.value.toFixed(3)} over ${psi.labels.length} bins`}>
          <line x1={0} x2={W} y1={plotH} y2={plotH} stroke="var(--color-ink)" strokeWidth={1} />
          {bins.map((b, i) => {
            const x = left + i * bw;
            const live = phase >= 1;
            return (
              <g key={b.label + i}>
                <rect x={x + bw * 0.12} width={bw * 0.36} y={plotH - h(b.p)} height={h(b.p)} fill="var(--color-ref)" rx={2} />
                <motion.rect
                  x={x + bw * 0.52}
                  width={bw * 0.36}
                  rx={2}
                  fill="var(--color-live)"
                  initial={false}
                  animate={{ y: plotH - h(live ? b.q : b.p), height: h(live ? b.q : b.p), opacity: live ? 1 : 0 }}
                  transition={t(0.9)}
                />
                <text x={x + bw / 2} y={plotH + 16} fontSize={bins.length > 10 ? 10 : 11.5} textAnchor="middle" fill="var(--color-ink-soft)">
                  {b.label.length > 13 ? b.label.slice(0, 12) + "…" : b.label}
                </text>
                {/* term bar */}
                <motion.rect
                  x={x + bw * 0.25}
                  width={bw * 0.5}
                  y={termTop}
                  rx={2}
                  fill={b.term > psi.flag / bins.length ? color : "var(--color-ink-soft)"}
                  initial={false}
                  animate={{ height: phase >= 2 ? Math.max(1, (Math.abs(b.term) / maxTerm) * termH) : 0 }}
                  transition={t(0.7)}
                />
                <motion.text
                  x={x + bw / 2}
                  y={termTop - 6}
                  fontSize={10.5}
                  textAnchor="middle"
                  fill="var(--color-ink)"
                  initial={false}
                  animate={{ opacity: phase >= 2 ? 1 : 0 }}
                >
                  {b.term >= 0.0005 ? b.term.toFixed(3) : "0"}
                </motion.text>
              </g>
            );
          })}
          <text x={0} y={termTop - 30} fontSize={12} fill="var(--color-ink-soft)">Contribution of each bin</text>
          {/* gauge */}
          <g transform={`translate(${left + 110},${termTop + termH + 40})`}>
            <text x={-110} y={14} fontSize={13} fontWeight={600} fill="var(--color-ink)">Total PSI</text>
            <rect x={0} y={4} width={gx(0.1)} height={12} fill="var(--color-flow-soft)" />
            <rect x={gx(0.1)} y={4} width={gx(0.25) - gx(0.1)} height={12} fill="var(--color-medium-soft)" />
            <rect x={gx(0.25)} y={4} width={520 - gx(0.25)} height={12} fill="var(--color-high-soft)" />
            {[0.1, 0.25].map((v) => (
              <g key={v}>
                <line x1={gx(v)} x2={gx(v)} y1={0} y2={22} stroke="var(--color-ink)" strokeWidth={1} />
                <text x={gx(v)} y={36} fontSize={11} textAnchor="middle" fill="var(--color-ink-soft)">{v.toFixed(2)}</text>
              </g>
            ))}
            <motion.rect
              x={0}
              y={6}
              height={8}
              rx={4}
              fill={color}
              initial={false}
              animate={{ width: phase >= 3 ? gx(psi.value) : 0 }}
              transition={t(1)}
            />
            <motion.text
              y={15}
              fontSize={17}
              fontWeight={700}
              fill={color}
              initial={false}
              animate={{ x: phase >= 3 ? Math.min(gx(psi.value) + 10, 535) : 10, opacity: phase >= 3 ? 1 : 0 }}
              transition={t(1)}
            >
              {psi.value.toFixed(3)}
            </motion.text>
            <text x={0} y={52} fontSize={12} fill="var(--color-ink-soft)">
              Green zone: no drift. Amber: medium. Red: high.
            </text>
          </g>
          <g transform={`translate(${W - 150}, 8)`}>
            <rect width={12} height={12} fill="var(--color-ref)" rx={2} />
            <text x={18} y={11} fontSize={12} fill="var(--color-ink)">reference (p)</text>
            <rect y={18} width={12} height={12} fill="var(--color-live)" rx={2} />
            <text x={18} y={29} fontSize={12} fill="var(--color-ink)">live window (q)</text>
          </g>
        </svg>
      </div>
      <div>
      <div className="mb-3 space-y-1">
        <p className="formula text-sm">PSI = Σ (q − p) · ln(q / p)</p>
        <p className="text-xs text-ink-soft">p = reference share, q = live share, both clipped at 0.0001</p>
      </div>
      <div className="mt-3 space-y-3">
        <p className="min-h-16 text-[0.98rem]" aria-live="polite">
          {captions[phase]}
          {categorical && psi.labels.length > MAX_BARS && " Small categories are combined into one bar here; the total uses every category."}
        </p>
        {!reduce && (
          <button className="btn shrink-0" onClick={replay}>
            Replay
          </button>
        )}
      </div>
      <p className="text-xs text-ink-soft">
        PSI is the symmetric KL divergence: KL(q‖p) + KL(p‖q). {fmt.int(psi.labels.length)} bins
        {categorical ? ", one per category plus “never seen”." : " from the reference quantiles."}
      </p>
      </div>
    </div>
  );
}

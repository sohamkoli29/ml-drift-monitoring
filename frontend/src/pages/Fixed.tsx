// "How drift is fixed": one real retraining attempt, step by step, from the numbers the
// retrain worker stored when it ran (GET /api/retraining/{i}).
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { scaleLinear } from "d3-scale";
import { fmt } from "../api";
import { useLive, useLiveFetch } from "../live";
import { Notice, Sheet } from "../components/bits";
import { Timeline } from "../components/Timeline";
import { usePhases } from "../explainers/usePhases";

interface Segment {
  segment: string;
  reference_share: number;
  recent_share: number;
  reference_positive_rate: number | null;
  recent_positive_rate: number | null;
  validation_rows: number;
  old_error: number | null;
  new_error: number | null;
}
interface Confusion { tp: number; fp: number; fn: number; tn: number }
interface Details {
  mix: {
    recent_rows: number;
    reference_rows: number;
    validation_rows: number;
    recent_weight: number;
    recent_weight_share: number;
    recent_ids: [number, number] | null;
    validation_ids: [number, number] | null;
    reference_positive_rate: number;
    recent_positive_rate: number | null;
  };
  confusion: { champion: Confusion; challenger: Confusion };
  segments: { feature: string; why?: "inputs" | "outcome"; segments: Segment[] }[];
}
interface AttemptFull {
  window: number;
  onset_window: number | null;
  champion: string;
  challenger: string;
  manual: boolean;
  recipe: string;
  champion_f1: number;
  challenger_f1: number;
  gain: number;
  champion_ms_per_row: number;
  challenger_ms_per_row: number;
  latency_ratio: number;
  rows: number;
  promote: boolean;
  reason: string;
  details?: Details;
  live_check?: { new_f1: number; old_f1: number; rows: number; new_version: string; old_version: string };
  promoted_after_window?: number;
}
interface Swap {
  pending?: boolean;
  message?: string;
  window_id: number;
  severity_new_reference: string;
  window_before: { id: number; severity: string } | null;
  features: { feature: string; psi_old_reference: number; psi_new_reference: number }[];
}
interface Detail {
  index: number;
  attempt: AttemptFull;
  swap: Swap | null;
  policy: { min_f1_gain: number; max_latency_ratio: number; post_check_rows: number };
}
interface Listing {
  attempts: { index: number; window: number; champion: string; challenger: string; promote: boolean; gain: number; manual: boolean; has_details: boolean; rolled_back: boolean }[];
}

const T = (reduce: boolean, d = 0.9, delay = 0) => ({ duration: reduce ? 0 : d, delay: reduce ? 0 : delay, ease: "easeInOut" as const });

function Step({ n, title, intro, children, onReplay, caption }: {
  n: number; title: string; intro: string; children: React.ReactNode; onReplay?: () => void; caption?: string;
}) {
  return (
    <Sheet className="mt-6">
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,760px)_minmax(220px,1fr)]">
        <div>{children}</div>
        <div>
          <div className="mb-1 text-sm text-ink-soft">Step {n} of 6</div>
          <h2 className="text-lg font-semibold">{title}</h2>
          <p className="mt-1 text-sm text-ink-soft">{intro}</p>
          {caption && <p className="mt-3 min-h-12 text-[0.98rem]" aria-live="polite">{caption}</p>}
          {onReplay && <button className="btn mt-3" onClick={onReplay}>Replay</button>}
        </div>
      </div>
    </Sheet>
  );
}

// ---- step 1: what changed in reality -----------------------------------------------------
function WhatChanged({ seg, feature, champion, animKey }: { seg: Segment[]; feature: string; champion: string; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 2, 1100);
  const W = 760;
  const rowH = 46;
  const left = 150;
  const H = seg.length * rowH + 40;
  const max = Math.max(0.6, ...seg.map((s) => Math.max(s.reference_positive_rate ?? 0, s.recent_positive_rate ?? 0)));
  const x = scaleLinear().domain([0, max]).range([left, W - 70]);
  const moved = [...seg].filter((s) => s.reference_positive_rate != null && s.recent_positive_rate != null)
    .sort((a, b) => Math.abs((b.recent_positive_rate ?? 0) - (b.reference_positive_rate ?? 0)) - Math.abs((a.recent_positive_rate ?? 0) - (a.reference_positive_rate ?? 0)))[0];
  const caption = moved
    ? `Biggest change: for ${fmt.feature(feature)} ${moved.segment}, the share earning over 50K went from ${fmt.pct(moved.reference_positive_rate)} in the training data to ${fmt.pct(moved.recent_positive_rate)} after drift. The old model still believes the old rate.`
    : "";
  return (
    <Step n={1} title="What changed in reality" onReplay={reduce ? undefined : replay} caption={phase >= 1 ? caption : "Grey: how often people in each group earned over 50K in the training data."}
      intro="The detectors noticed the inputs moved. Labels collected since then show whether the outcome moved too, which is what a retrained model can learn.">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Share earning over 50K by ${fmt.feature(feature)}, before and after drift`}>
        {x.ticks(5).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={10} y2={H - 26} stroke="var(--color-rule)" strokeWidth={0.8} />
            <text x={x(t)} y={H - 10} fontSize={11} textAnchor="middle" fill="var(--color-ref)">{fmt.pct(t, 0)}</text>
          </g>
        ))}
        {seg.map((s, i) => {
          const y = 14 + i * rowH;
          return (
            <g key={s.segment}>
              <text x={left - 10} y={y + 17} fontSize={13} textAnchor="end" fill="var(--color-ink)">{s.segment.length > 18 ? s.segment.slice(0, 17) + "…" : s.segment}</text>
              <rect x={left} y={y} height={13} width={x(s.reference_positive_rate ?? 0) - left} fill="var(--color-ref)" rx={2} />
              <motion.rect x={left} y={y + 16} height={13} rx={2} fill="var(--color-live)" initial={false}
                animate={{ width: phase >= 1 ? x(s.recent_positive_rate ?? 0) - left : 0 }} transition={T(reduce, 0.9, i * 0.06)} />
              <motion.text y={y + 27} fontSize={11.5} fill="var(--color-ink)" initial={false}
                animate={{ x: phase >= 1 ? x(s.recent_positive_rate ?? 0) + 6 : left + 6, opacity: phase >= 1 ? 1 : 0 }} transition={T(reduce, 0.9, i * 0.06)}>
                {fmt.pct(s.recent_positive_rate, 0)}
              </motion.text>
              <text x={x(s.reference_positive_rate ?? 0) + 6} y={y + 11} fontSize={11.5} fill="var(--color-ink-soft)">{fmt.pct(s.reference_positive_rate, 0)}</text>
            </g>
          );
        })}
      </svg>
      <div className="mt-1 flex gap-5 text-sm">
        <span className="inline-flex items-center gap-2"><span className="h-3 w-3 rounded-sm bg-ref" />{`training data (what v${champion} learned)`}</span>
        <span className="inline-flex items-center gap-2"><span className="h-3 w-3 rounded-sm bg-live" />labelled rows since drift began</span>
      </div>
    </Step>
  );
}

// ---- step 2: the training mix ------------------------------------------------------------
function Mix({ d, a, animKey }: { d: Details; a: AttemptFull; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 3, 1100);
  const m = d.mix;
  const W = 760;
  const total = m.reference_rows + m.recent_rows * m.recent_weight;
  const unit = (W - 20) / total;
  const refW = m.reference_rows * unit;
  const recW = m.recent_rows * unit * (phase >= 1 ? m.recent_weight : 1);
  const captions = [
    `${fmt.int(m.reference_rows)} rows from the original training data keep what still holds.`,
    `${fmt.int(m.recent_rows)} labelled rows from after the drift, each counted ${m.recent_weight}x, so they carry ${fmt.pct(m.recent_weight_share, 0)} of the weight.`,
    `The newest ${fmt.int(m.validation_rows)} rows are held back. Neither model trains on them; they decide the verdict.`,
  ];
  return (
    <Step n={2} title="What the challenger is trained on" onReplay={reduce ? undefined : replay} caption={captions[phase]}
      intro={`Recipe "${a.recipe}": recent rows count more, so the model leans towards the new situation without forgetting the old one.`}>
      <svg viewBox={`0 0 ${W} 190`} className="w-full" role="img" aria-label="Training mix of old and recent rows, and the held-back validation rows">
        <text x={10} y={22} fontSize={12.5} fill="var(--color-ink-soft)">Influence on the new model</text>
        <rect x={10} y={32} width={refW} height={46} fill="var(--color-ref)" rx={4} />
        <text x={18} y={60} fontSize={13} fill="white" fontWeight={600}>{refW > 120 ? `older rows ${fmt.int(m.reference_rows)}` : ""}</text>
        <motion.rect x={10 + refW + 3} y={32} height={46} rx={4} fill="var(--color-live)" initial={false}
          animate={{ width: Math.max(4, recW - 3) }} transition={T(reduce, 1)} />
        <motion.text y={60} fontSize={13} fill="white" fontWeight={600} initial={false}
          animate={{ x: 10 + refW + 12, opacity: recW > 140 ? 1 : 0 }} transition={T(reduce, 1)}>
          {`recent rows ${fmt.int(m.recent_rows)} × ${phase >= 1 ? m.recent_weight : 1}`}
        </motion.text>
        <motion.g initial={false} animate={{ opacity: phase >= 2 ? 1 : 0, y: phase >= 2 ? 0 : -12 }} transition={T(reduce, 0.7)}>
          <text x={10} y={118} fontSize={12.5} fill="var(--color-ink-soft)">Held back to judge both models</text>
          <rect x={10} y={128} width={Math.max(60, m.validation_rows * unit * m.recent_weight)} height={34} fill="white" stroke="var(--color-ink)" strokeDasharray="5 4" rx={4} />
          <text x={20} y={150} fontSize={13} fill="var(--color-ink)">{fmt.int(m.validation_rows)} newest rows</text>
        </motion.g>
      </svg>
      <p className="mt-1 text-xs text-ink-soft">
        Share earning over 50K: {fmt.pct(m.reference_positive_rate)} in the original training data,{" "}
        {fmt.pct(m.recent_positive_rate)} in the recent rows.
        {m.recent_ids && ` Recent rows are log ids ${fmt.int(m.recent_ids[0])} to ${fmt.int(m.recent_ids[1])}.`}
      </p>
    </Step>
  );
}

// ---- step 3: the test --------------------------------------------------------------------
function Matrix({ c, x, label, color, show, reduce }: { c: Confusion; x: number; label: string; color: string; show: boolean; reduce: boolean }) {
  const cells: [keyof Confusion, string, number, number][] = [
    ["tp", "said >50K, right", 0, 0], ["fn", "missed a >50K", 1, 0], ["fp", "said >50K, wrong", 0, 1], ["tn", "said ≤50K, right", 1, 1],
  ];
  const max = Math.max(c.tp, c.fn, c.fp, c.tn, 1);
  const size = 120;
  return (
    <g transform={`translate(${x},26)`}>
      <text x={0} y={-8} fontSize={14} fontWeight={650} fill="var(--color-ink)">{label}</text>
      {cells.map(([k, name, cx, cy]) => {
        const v = c[k];
        const side = Math.sqrt(v / max) * size;
        const good = k === "tp" || k === "tn";
        return (
          <g key={k} transform={`translate(${cx * (size + 14)},${cy * (size + 30)})`}>
            <rect width={size} height={size} fill="none" stroke="var(--color-rule)" />
            <motion.rect x={(size - side) / 2} y={(size - side) / 2} width={side} height={side} rx={3}
              fill={good ? color : "var(--color-high)"} opacity={good ? 0.85 : 0.75} initial={false}
              animate={{ scale: show ? 1 : 0 }} style={{ originX: 0.5, originY: 0.5 }} transition={T(reduce, 0.8)} />
            <text x={size / 2} y={size / 2 + 5} fontSize={15} fontWeight={700} textAnchor="middle" fill={show && side > 40 ? "white" : "var(--color-ink)"}>{show ? fmt.int(v) : ""}</text>
            <text x={size / 2} y={size + 16} fontSize={11} textAnchor="middle" fill="var(--color-ink-soft)">{name}</text>
          </g>
        );
      })}
    </g>
  );
}

function TheTest({ d, a, gate, animKey }: { d: Details; a: AttemptFull; gate: number; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 3, 1200);
  const W = 760;
  const lo = Math.min(a.champion_f1, a.challenger_f1) - 0.08;
  const hi = Math.max(a.champion_f1, a.challenger_f1) + 0.04;
  const bx = scaleLinear().domain([lo, hi]).range([150, W - 80]);
  const captions = [
    `The old champion v${a.champion} scores the ${fmt.int(a.rows)} held-back rows.`,
    `The challenger v${a.challenger} scores the same rows. Fewer red squares means fewer mistakes.`,
    a.reason,
  ];
  return (
    <Step n={3} title="Old model and new model, on rows neither has seen" onReplay={reduce ? undefined : replay} caption={captions[phase]}
      intro={`The challenger is promoted only if its F1 beats the champion's by at least +${gate.toFixed(2)} and it is at most 1.5x slower.`}>
      <svg viewBox={`0 0 ${W} 420`} className="w-full" role="img" aria-label={`Confusion matrices and F1: v${a.champion} ${a.champion_f1.toFixed(3)}, v${a.challenger} ${a.challenger_f1.toFixed(3)}`}>
        <Matrix c={d.confusion.champion} x={20} label={`Champion v${a.champion}`} color="var(--color-ref)" show reduce={reduce} />
        <Matrix c={d.confusion.challenger} x={410} label={`Challenger v${a.challenger}`} color="var(--color-flow)" show={phase >= 1} reduce={reduce} />
        <motion.g initial={false} animate={{ opacity: phase >= 2 ? 1 : 0 }} transition={T(reduce, 0.5)} transform="translate(0,350)">
          {[["Champion", a.champion_f1, "var(--color-ref)", 0], ["Challenger", a.challenger_f1, a.promote ? "var(--color-flow)" : "var(--color-high)", 26]].map(([name, v, color, dy]) => (
            <g key={name as string} transform={`translate(0,${dy})`}>
              <text x={140} y={12} fontSize={13} textAnchor="end" fill="var(--color-ink)">{name as string} F1</text>
              <motion.rect x={150} y={2} height={13} rx={3} fill={color as string} initial={false}
                animate={{ width: phase >= 2 ? bx(v as number) - 150 : 0 }} transition={T(reduce, 0.9)} />
              <text x={bx(v as number) + 6} y={13} fontSize={13} fontWeight={650} fill="var(--color-ink)">{(v as number).toFixed(3)}</text>
            </g>
          ))}
          <line x1={bx(a.champion_f1 + gate)} x2={bx(a.champion_f1 + gate)} y1={-6} y2={48} stroke="var(--color-ink)" strokeWidth={1.6} strokeDasharray="3 3" />
          <text x={bx(a.champion_f1 + gate)} y={62} fontSize={11.5} textAnchor="middle" fill="var(--color-ink-soft)">gate: champion + {gate.toFixed(2)}</text>
        </motion.g>
      </svg>
      <p className="mt-1 text-xs text-ink-soft">
        Speed: {fmt.num(a.challenger_ms_per_row, 4)} ms per row against {fmt.num(a.champion_ms_per_row, 4)} ({a.latency_ratio.toFixed(2)}x).
        On about {fmt.int(a.rows)} rows F1 varies by roughly ±0.03 from sampling alone, which is why step 6 exists.
      </p>
    </Step>
  );
}

// ---- step 4: which mistakes got fixed ----------------------------------------------------
function Fixed({ seg, feature, a, animKey }: { seg: Segment[]; feature: string; a: AttemptFull; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 2, 1100);
  const W = 760;
  const rowH = 40;
  const left = 150;
  const rows = seg.filter((s) => s.old_error != null && s.validation_rows >= 10);
  const H = rows.length * rowH + 40;
  const max = Math.max(0.3, ...rows.map((s) => Math.max(s.old_error ?? 0, s.new_error ?? 0))) + 0.03;
  const x = scaleLinear().domain([0, max]).range([left, W - 60]);
  const best = [...rows].sort((p, q) => ((q.old_error ?? 0) - (q.new_error ?? 0)) - ((p.old_error ?? 0) - (p.new_error ?? 0)))[0];
  const caption = best && phase >= 1
    ? `Largest fix: ${fmt.feature(feature)} ${best.segment}, error rate ${fmt.pct(best.old_error)} with v${a.champion} and ${fmt.pct(best.new_error)} with v${a.challenger} (${fmt.int(best.validation_rows)} rows).`
    : `Grey dots: how often v${a.champion} was wrong in each group of held-back rows.`;
  if (!rows.length) return null;
  return (
    <Step n={4} title="Which mistakes the new model fixed" onReplay={reduce ? undefined : replay} caption={caption}
      intro="Error rate per group on the held-back rows. Arrows pointing left are groups where the new model is right more often.">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Error rate by ${fmt.feature(feature)} for the old and new model`}>
        {x.ticks(5).map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={8} y2={H - 26} stroke="var(--color-rule)" strokeWidth={0.8} />
            <text x={x(t)} y={H - 10} fontSize={11} textAnchor="middle" fill="var(--color-ref)">{fmt.pct(t, 0)}</text>
          </g>
        ))}
        {rows.map((s, i) => {
          const y = 22 + i * rowH;
          const better = (s.new_error ?? 0) <= (s.old_error ?? 0);
          const color = better ? "var(--color-flow)" : "var(--color-high)";
          return (
            <g key={s.segment}>
              <text x={left - 10} y={y + 4} fontSize={13} textAnchor="end" fill="var(--color-ink)">{s.segment.length > 18 ? s.segment.slice(0, 17) + "…" : s.segment}</text>
              <motion.line x1={x(s.old_error ?? 0)} y1={y} y2={y} stroke={color} strokeWidth={3} initial={false}
                animate={{ x2: phase >= 1 ? x(s.new_error ?? 0) : x(s.old_error ?? 0) }} transition={T(reduce, 0.9, i * 0.05)} />
              <circle cx={x(s.old_error ?? 0)} cy={y} r={6} fill="var(--color-ref)" />
              <motion.circle cy={y} r={6} fill={color} initial={false}
                animate={{ cx: phase >= 1 ? x(s.new_error ?? 0) : x(s.old_error ?? 0), opacity: phase >= 1 ? 1 : 0 }} transition={T(reduce, 0.9, i * 0.05)} />
            </g>
          );
        })}
      </svg>
    </Step>
  );
}

// ---- step 5: why the alarms stop ---------------------------------------------------------
function SwapStep({ swap, a, animKey }: { swap: Swap | null; a: AttemptFull; animKey: string }) {
  const { phase, replay, reduce } = usePhases(animKey, 2, 1300);
  if (!a.promote)
    return (
      <Step n={5} title="Why the alarms stop" intro="Only a promoted model changes what the monitor compares against.">
        <Notice tone="empty">This challenger was rejected, so v{a.champion} kept serving and the monitor kept its old reference. The policy waits out its cooldown before trying again.</Notice>
      </Step>
    );
  if (!swap || swap.pending)
    return (
      <Step n={5} title="Why the alarms stop" intro="After a promotion the monitor compares new windows with the rows the new model learned from.">
        <Notice tone="empty">{swap?.message ?? "Waiting for the first window after the swap."}</Notice>
      </Step>
    );
  const W = 760;
  const rowH = 30;
  const left = 150;
  const H = swap.features.length * rowH + 44;
  const max = Math.max(0.3, ...swap.features.map((f) => f.psi_old_reference)) * 1.05;
  const x = scaleLinear().domain([0, max]).range([left, W - 60]);
  const color = (v: number) => (v > 0.25 ? "var(--color-high)" : v >= 0.1 ? "var(--color-medium)" : "var(--color-flow)");
  const caption = phase === 0
    ? `Window ${swap.window_id} measured against the old training data: still far apart, so the alarm would keep ringing.`
    : `The same window against the new reference (the post-drift rows v${a.challenger} learned from): severity "${swap.severity_new_reference}". The world has not changed back; the baseline moved to match it.`;
  return (
    <Step n={5} title="Why the alarms stop" onReplay={reduce ? undefined : replay} caption={caption}
      intro="After a promotion the monitor compares new windows with the rows the new model learned from. The drift is not undone; the system has adopted it.">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`PSI of window ${swap.window_id} against the old and the new reference`}>
        {[0.1, 0.25].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={8} y2={H - 26} stroke="var(--color-ink)" strokeWidth={0.8} strokeDasharray="3 3" />
            <text x={x(t)} y={H - 10} fontSize={11} textAnchor="middle" fill="var(--color-ink-soft)">PSI {t}</text>
          </g>
        ))}
        {swap.features.map((f, i) => {
          const v = phase >= 1 ? f.psi_new_reference : f.psi_old_reference;
          const y = 12 + i * rowH;
          return (
            <g key={f.feature}>
              <text x={left - 10} y={y + 13} fontSize={13} textAnchor="end" fill="var(--color-ink)">{fmt.feature(f.feature)}</text>
              <motion.rect x={left} y={y} height={18} rx={3} initial={false}
                animate={{ width: Math.max(2, x(v) - left), fill: color(v) }} transition={T(reduce, 1, i * 0.05)} />
              <motion.text y={y + 14} fontSize={12} fill="var(--color-ink)" initial={false}
                animate={{ x: Math.max(left, x(v)) + 6 }} transition={T(reduce, 1, i * 0.05)}>
                {v.toFixed(3)}
              </motion.text>
            </g>
          );
        })}
      </svg>
    </Step>
  );
}

// ---- step 6: live check ------------------------------------------------------------------
function Verify({ a, rows }: { a: AttemptFull; rows: number }) {
  const lc = a.live_check;
  let body: React.ReactNode;
  if (!a.promote) body = <Notice tone="empty">Not needed: nothing was promoted.</Notice>;
  else if (!lc) body = <Notice>Waiting for {fmt.int(rows)} fresh labelled rows served by v{a.challenger}. Then both models are scored on exactly those rows.</Notice>;
  else {
    const passed = lc.new_f1 >= lc.old_f1;
    body = (
      <div className="space-y-2">
        {[[`v${lc.new_version} (now serving)`, lc.new_f1, passed ? "var(--color-flow)" : "var(--color-high)"], [`v${lc.old_version} (what it would have scored)`, lc.old_f1, "var(--color-ref)"]].map(([name, v, color]) => (
          <div key={name as string} className="grid grid-cols-[15rem_1fr_3.5rem] items-center gap-3 text-sm">
            <span>{name as string}</span>
            <div className="h-3 rounded-full bg-rule"><div className="h-3 rounded-full transition-[width] duration-700" style={{ width: `${(v as number) * 100}%`, background: color as string }} /></div>
            <span className="font-semibold">{(v as number).toFixed(3)}</span>
          </div>
        ))}
        <p className={`pt-2 font-semibold ${passed ? "text-flow" : "text-high"}`}>
          {passed ? `Passed: v${lc.new_version} stays the champion.` : `Failed: rolled back to v${lc.old_version}, and the old reference was restored.`}
        </p>
      </div>
    );
  }
  return (
    <Step n={6} title="The live check" intro={`Validation on a few hundred rows can be lucky. After ${fmt.int(rows)} fresh labelled live rows, the new model is compared with what the old champion would have scored on the same rows; if it lost, the system rolls back on its own.`}>
      {body}
    </Step>
  );
}

export function FixedPage() {
  const { windows, events } = useLive();
  const { data: listing } = useLiveFetch<Listing>("/api/retraining");
  const [index, setIndex] = useState<number | null>(null);
  const attempts = listing?.attempts ?? [];
  const chosen = index ?? (attempts.length ? attempts[attempts.length - 1].index : null);
  const { data, error } = useLiveFetch<Detail>(chosen != null ? `/api/retraining/${chosen}` : null, [chosen]);
  const [feature, setFeature] = useState<string | null>(null);
  const segs = data?.attempt.details?.segments ?? [];
  useEffect(() => setFeature(null), [chosen]);
  const feat = feature ?? segs.find((s) => s.why === "outcome")?.feature ?? segs[0]?.feature ?? null;
  const seg = segs.find((s) => s.feature === feat)?.segments ?? [];
  const key = `${chosen}-${feat}`;

  return (
    <>
      <div className="max-w-[72ch]">
        <h1 className="text-[1.75rem] font-semibold">How drift is fixed</h1>
        <p className="mt-2 text-ink-soft">
          Detecting drift is half the loop. This page replays one real retraining attempt from the
          numbers stored when it ran: what changed, what the new model learned from, how it was
          judged, why the alarms stop after a promotion, and how it is checked again on live data.
        </p>
      </div>

      {!attempts.length ? (
        <div className="mt-6">
          <Notice tone="empty">
            No retraining attempt yet. Run the guided demo on the <Link className="underline" to="/">Loop</Link> page;
            the first attempt starts a few windows after the drift begins (around window 10).
          </Notice>
        </div>
      ) : (
        <>
          <div className="mt-5 flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-sm">
              Attempt
              <select className="field" value={chosen ?? ""} onChange={(e) => setIndex(Number(e.target.value))}>
                {attempts.map((a) => (
                  <option key={a.index} value={a.index}>
                    {`${a.index + 1}: window ${a.window}, v${a.champion} vs v${a.challenger}, ${a.promote ? (a.rolled_back ? "promoted then rolled back" : "promoted") : "rejected"}${a.manual ? " (manual)" : ""}`}
                  </option>
                ))}
              </select>
            </label>
            {segs.length > 0 && (
              <div className="flex flex-wrap items-center gap-2 text-sm" role="group" aria-label="Group people by">
                <span className="text-ink-soft">Group people by</span>
                {segs.map((s) => (
                  <button key={s.feature} onClick={() => setFeature(s.feature)} aria-pressed={s.feature === feat}
                    className={`rounded-full border-[1.5px] px-3 py-1 ${s.feature === feat ? "border-ink bg-ink text-sheet" : "border-rule bg-sheet hover:border-ink"}`}>
                    {fmt.feature(s.feature)}
                    {s.why === "outcome" && <span className={s.feature === feat ? "text-sheet/70" : "text-ink-soft"}> (outcome changed most)</span>}
                  </button>
                ))}
                <span className="text-xs text-ink-soft">The first groupings are the inputs that drifted most; the last is where the share earning over 50K moved most.</span>
              </div>
            )}
          </div>
          {error && <div className="mt-4"><Notice tone="error">{error}</Notice></div>}
          {data && !data.attempt.details && (
            <div className="mt-4"><Notice>This attempt ran before the app stored retraining details; run the demo again to see every step.</Notice></div>
          )}
          {data && data.attempt.details && feat && (
            <>
              <WhatChanged seg={seg} feature={feat} champion={data.attempt.champion} animKey={key} />
              <Mix d={data.attempt.details} a={data.attempt} animKey={`${chosen}`} />
              <TheTest d={data.attempt.details} a={data.attempt} gate={data.policy.min_f1_gain} animKey={`${chosen}`} />
              <Fixed seg={seg} feature={feat} a={data.attempt} animKey={key} />
              <SwapStep swap={data.swap} a={data.attempt} animKey={`${chosen}-${data.swap?.window_id}`} />
              <Verify a={data.attempt} rows={data.policy.post_check_rows} />
            </>
          )}
          <Sheet className="mt-6">
            <h2 className="mb-2 text-lg font-semibold">The result over time</h2>
            <p className="mb-3 text-sm text-ink-soft">Live F1 per window with the serving model underneath. The dot marks where this attempt's verdict landed.</p>
            <Timeline windows={windows} events={events} />
          </Sheet>
        </>
      )}
    </>
  );
}

// The closed loop drawn as one continuous trace. The active stage pulses, finished
// stages fill, and a dashed current flows along the trace into the active stage.
// Everything shown comes from /api/status and the event log.
import { motion, useReducedMotion } from "framer-motion";
import type { Attempt, LoopEvent, Status } from "../api";
import { DETECTOR_NAMES, DETECTORS, fmt } from "../api";
import { LEVEL_COLOR, LEVEL_WORD } from "./bits";

type StageState = "pending" | "active" | "done" | "failed" | "skipped";

const STAGES = [
  "Measure drift",
  "Detectors agree",
  "Collect labelled data",
  "Train challenger",
  "Champion vs challenger",
  "Promote or keep",
  "Verify live",
  "Roll back",
] as const;

// node centres on a 1200 x 430 canvas: top row left to right, bottom row right to left
const POS: [number, number][] = [
  [160, 95], [420, 95], [680, 95], [940, 95],
  [940, 335], [680, 335], [420, 335], [160, 335],
];
const W = 210;
const H = 104;

function segmentPath(i: number): string {
  const [x1, y1] = POS[i];
  const [x2, y2] = POS[(i + 1) % 8];
  if (i === 3) return `M${x1 + W / 2},${y1} H1090 Q1130,${y1} 1130,${y1 + 40} V${y2 - 40} Q1130,${y2} 1090,${y2} H${x2 + W / 2}`;
  if (i === 7) return `M${x1 - W / 2},${y1} H70 Q30,${y1} 30,${y1 - 40} V${y2 + 40} Q30,${y2} 70,${y2} H${x2 - W / 2}`;
  if (y1 === y2) return `M${x1 + (x2 > x1 ? W / 2 : -W / 2)},${y1} H${x2 + (x2 > x1 ? -W / 2 : W / 2)}`;
  return "";
}

interface Derived {
  states: StageState[];
  active: number;
  attempt: Attempt | null;
  cycle: LoopEvent[];
}

/** Work out each stage's state from the policy stage and the events of the latest cycle. */
export function deriveStages(status: Status, events: LoopEvent[], attempts: Attempt[]): Derived {
  let start = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type === "retrain_triggered" || events[i].type === "reset" ||
        (events[i].type === "training_started" && !events.slice(0, i).some((e) => e.type === "retrain_triggered"))) {
      start = i;
      break;
    }
  }
  const cycle = events.slice(start);
  const has = (t: string) => cycle.some((e) => e.type === t);
  const attempt = attempts.length ? attempts[attempts.length - 1] : null;
  const s: StageState[] = Array(8).fill("pending");
  const lw = status.latest_window;
  const triggered = has("retrain_triggered") || has("training_started");
  let active = 0;

  if (status.stage === "watching" && !triggered) {
    active = 0;
    if (lw) s[0] = "active";
    if (lw && lw.severity !== "none" && lw.n_agreeing >= Math.min(status.policy.required.min_agreeing, Math.max(lw.n_applicable, 1))) s[1] = "active";
  } else {
    s[0] = "done";
    s[1] = "done";
    if (status.stage === "collecting") {
      s[2] = "active";
      active = 2;
    } else if (status.stage === "training") {
      s[2] = "done";
      s[3] = "active";
      active = 3;
    } else {
      s[2] = "done";
      s[3] = has("challenger_trained") ? "done" : "pending";
      s[4] = has("validation_result") ? "done" : "pending";
      if (has("promoted")) {
        s[5] = "done";
        if (status.stage === "verifying") {
          s[6] = "active";
          active = 6;
        } else if (has("rolled_back")) {
          s[6] = "failed";
          s[7] = "done";
          active = 0;
        } else if (has("verify_passed")) {
          s[6] = "done";
          s[7] = "skipped";
          active = 0;
        }
      } else if (has("kept")) {
        s[5] = "done";
        s[6] = "skipped";
        s[7] = "skipped";
        active = 0;
      }
    }
  }
  if (has("rolled_back") && status.stage === "watching" && !has("promoted")) {
    s[7] = "done"; // manual rollback
  }
  return { states: s, active, attempt, cycle };
}

const STROKE: Record<StageState, string> = {
  pending: "var(--color-rule)",
  active: "var(--color-live)",
  done: "var(--color-flow)",
  failed: "var(--color-high)",
  skipped: "var(--color-rule)",
};
const FILL: Record<StageState, string> = {
  pending: "var(--color-sheet)",
  active: "white",
  done: "var(--color-flow-soft)",
  failed: "var(--color-high-soft)",
  skipped: "var(--color-paper)",
};

function Bar({ x, y, w, value, color }: { x: number; y: number; w: number; value: number; color: string }) {
  const reduce = useReducedMotion();
  return (
    <g>
      <rect x={x} y={y} width={w} height={7} rx={3.5} fill="var(--color-rule)" />
      <motion.rect
        x={x}
        y={y}
        height={7}
        rx={3.5}
        fill={color}
        initial={false}
        animate={{ width: Math.max(0, Math.min(1, value)) * w }}
        transition={{ duration: reduce ? 0 : 0.8, ease: "easeOut" }}
      />
    </g>
  );
}

function StageBody({ i, status, attempt, cycle }: { i: number; status: Status; attempt: Attempt | null; cycle: LoopEvent[] }) {
  const lw = status.latest_window;
  const left = -W / 2 + 14;
  const line = (y: number, text: string, color = "var(--color-ink-soft)", weight = 450) => (
    <text x={left} y={y} fontSize={13} fill={color} fontWeight={weight}>
      {text}
    </text>
  );
  switch (i) {
    case 0:
      if (!lw) return line(20, "Waiting for 1,000 rows");
      return (
        <>
          {line(14, `Window ${lw.id}`)}
          {line(34, LEVEL_WORD[lw.severity], LEVEL_COLOR[lw.severity], 650)}
        </>
      );
    case 1: {
      const trig = cycle.find((e) => e.type === "retrain_triggered");
      if (status.stage !== "watching" || (trig && cycle.some((e) => e.type === "verify_passed" || e.type === "kept" || e.type === "rolled_back"))) {
        if (trig) return line(20, `Agreed at window ${trig.window_id}`, "var(--color-flow)", 600);
      }
      const w = lw ? cycle.find((e) => e.type === "window_analysed" && e.window_id === lw.id) : null;
      const agreeing = (w?.payload.agreeing as string[]) ?? [];
      const applicable = (w?.payload.applicable as string[]) ?? [];
      return (
        <>
          {DETECTORS.map((d, k) => {
            const on = agreeing.includes(d);
            const can = applicable.includes(d) || !applicable.length;
            return (
              <g key={d} transform={`translate(${left + k * 62},4)`}>
                <circle cx={6} cy={6} r={6} fill={on ? "var(--color-live)" : "white"} stroke={can ? "var(--color-live)" : "var(--color-rule)"} strokeWidth={2} />
                <text x={16} y={10} fontSize={11.5} fill={can ? "var(--color-ink)" : "var(--color-ref)"}>
                  {d === "wasserstein" ? "W" : DETECTOR_NAMES[d]}
                </text>
              </g>
            );
          })}
          {line(38, lw ? `${lw.n_agreeing} of ${lw.n_applicable || 3} agree` : "No votes yet")}
        </>
      );
    }
    case 2: {
      const p = status.progress && !status.progress.verifying ? status.progress : null;
      const need = p?.need ?? status.policy.required.min_labeled_rows;
      const finished = cycle.some((e) => e.type === "training_started");
      const have = status.stage === "collecting" ? p?.have ?? 0 : finished ? need : 0;
      return (
        <>
          <Bar x={left} y={4} w={W - 28} value={have / need} color="var(--color-flow)" />
          {line(34, `${fmt.int(Math.min(have, need))} of ${fmt.int(need)} rows`)}
        </>
      );
    }
    case 3: {
      const ev = [...cycle].reverse().find((e) => e.type === "challenger_trained");
      if (status.stage === "training") return line(20, "Training now…", "var(--color-live)", 600);
      return line(20, ev ? `v${ev.payload.version} in ${ev.payload.seconds} s` : "Not needed yet");
    }
    case 4: {
      if (!attempt || !cycle.some((e) => e.type === "validation_result")) return line(20, "Nothing to compare yet");
      const lo = Math.min(attempt.champion_f1, attempt.challenger_f1) - 0.1;
      const scale = (v: number) => (v - lo) / (Math.max(attempt.champion_f1, attempt.challenger_f1) + 0.03 - lo);
      const gate = scale(attempt.champion_f1 + 0.01);
      const bw = W - 80;
      return (
        <>
          <text x={left} y={9} fontSize={11.5} fill="var(--color-ink-soft)">v{attempt.champion}</text>
          <Bar x={left + 30} y={2} w={bw} value={scale(attempt.champion_f1)} color="var(--color-ref)" />
          <text x={left} y={27} fontSize={11.5} fill="var(--color-ink-soft)">v{attempt.challenger}</text>
          <Bar x={left + 30} y={20} w={bw} value={scale(attempt.challenger_f1)} color={attempt.promote ? "var(--color-flow)" : "var(--color-high)"} />
          <line x1={left + 30 + gate * bw} x2={left + 30 + gate * bw} y1={-2} y2={32} stroke="var(--color-ink)" strokeDasharray="2 2" />
          {line(46, `F1 ${fmt.f1(attempt.champion_f1)} vs ${fmt.f1(attempt.challenger_f1)}; gate +0.01`)}
        </>
      );
    }
    case 5: {
      const promoted = [...cycle].reverse().find((e) => e.type === "promoted");
      const kept = [...cycle].reverse().find((e) => e.type === "kept");
      if (promoted) return line(20, `Promoted v${promoted.payload.version}`, "var(--color-flow)", 650);
      if (kept) return line(20, `Kept v${status.serving.model_version}: gain too small`, "var(--color-medium)", 600);
      return line(20, "Waiting for a verdict");
    }
    case 6: {
      const p = status.progress?.verifying ? status.progress : null;
      const passed = cycle.find((e) => e.type === "verify_passed");
      const failed = cycle.find((e) => e.type === "rolled_back");
      if (p && status.stage === "verifying")
        return (
          <>
            <Bar x={left} y={4} w={W - 28} value={p.have / p.need} color="var(--color-live)" />
            {line(34, `${fmt.int(p.have)} of ${fmt.int(p.need)} live labels`)}
          </>
        );
      if (passed) return line(20, `Passed: F1 ${fmt.f1(passed.payload.new_f1 as number)} vs ${fmt.f1(passed.payload.old_f1 as number)}`, "var(--color-flow)", 600);
      if (failed) return line(20, `Failed: F1 ${fmt.f1(failed.payload.new_f1 as number)} vs ${fmt.f1(failed.payload.old_f1 as number)}`, "var(--color-high)", 600);
      return line(20, "After a promotion");
    }
    case 7: {
      const rb = [...cycle].reverse().find((e) => e.type === "rolled_back");
      if (rb) return line(20, `Back to v${rb.payload.to_version}`, "var(--color-high)", 650);
      return line(20, "Only if live F1 drops");
    }
  }
  return null;
}

export function LoopCircuit({ status, events, attempts }: { status: Status; events: LoopEvent[]; attempts: Attempt[] }) {
  const reduce = useReducedMotion();
  const { states, active, attempt, cycle } = deriveStages(status, events, attempts);
  const incoming = (active + 7) % 8;

  return (
    <figure className="m-0">
      <svg
        viewBox="0 0 1200 430"
        className="hidden w-full md:block"
        role="img"
        aria-label={`The retraining loop. Current stage: ${STAGES[active]}.`}
      >
        {/* trace segments */}
        {POS.map((_, i) => {
          const from = states[i];
          const to = states[(i + 1) % 8];
          const lit = (from === "done" || from === "active") && (to === "done" || to === "active" || to === "failed");
          const isIncoming = i === incoming && states[active] === "active";
          return (
            <g key={i}>
              <path d={segmentPath(i)} fill="none" stroke="var(--color-rule)" strokeWidth={5} strokeLinecap="round" />
              {lit && !isIncoming && (
                <path d={segmentPath(i)} fill="none" stroke="var(--color-flow)" strokeWidth={5} strokeLinecap="round" />
              )}
              {isIncoming && (
                <path d={segmentPath(i)} fill="none" stroke="var(--color-live)" strokeWidth={5} strokeLinecap="round" className={reduce ? "" : "trace-flow"} />
              )}
            </g>
          );
        })}
        {/* stages */}
        {STAGES.map((name, i) => {
          const [cx, cy] = POS[i];
          const st = states[i];
          return (
            <g key={name} transform={`translate(${cx},${cy})`}>
              {st === "active" && (
                <rect x={-W / 2} y={-H / 2} width={W} height={H} rx={12} fill="none" stroke="var(--color-live)" className={reduce ? "" : "stage-pulse"} />
              )}
              <rect
                x={-W / 2}
                y={-H / 2}
                width={W}
                height={H}
                rx={12}
                fill={FILL[st]}
                stroke={STROKE[st]}
                strokeWidth={st === "pending" || st === "skipped" ? 1.5 : 2.5}
                strokeDasharray={st === "skipped" ? "5 5" : undefined}
              />
              <text x={-W / 2 + 14} y={-H / 2 + 24} fontSize={15.5} fontWeight={650} fill="var(--color-ink)">
                {name}
              </text>
              <g transform={`translate(0,${-H / 2 + 44})`}>
                <StageBody i={i} status={status} attempt={attempt} cycle={cycle} />
              </g>
            </g>
          );
        })}
        <text x={600} y={222} textAnchor="middle" fontSize={15} fill="var(--color-ink-soft)">
          {status.stage === "watching" ? "Watching every 1,000 predictions" : `Now: ${STAGES[active].toLowerCase()}`}
        </text>
      </svg>
      {/* narrow screens: the same loop as a list */}
      <ol className="space-y-2 md:hidden">
        {STAGES.map((name, i) => (
          <li
            key={name}
            className="rounded-md border-2 px-3 py-2"
            style={{ borderColor: STROKE[states[i]], background: FILL[states[i]], borderStyle: states[i] === "skipped" ? "dashed" : "solid" }}
          >
            <div className="font-semibold">{name}</div>
            <div className="text-sm text-ink-soft">
              {states[i] === "active" ? "In progress" : states[i] === "done" ? "Done" : states[i] === "failed" ? "Failed" : states[i] === "skipped" ? "Skipped" : "Waiting"}
            </div>
          </li>
        ))}
      </ol>
    </figure>
  );
}

// Why the system did or did not retrain: per-window votes, the agreement rule, the
// persistence streak and cooldown, plus the controls for the retrain worker.
import { useState } from "react";
import type { Detector, Models, WindowSummary } from "../api";
import { DETECTOR_NAMES, DETECTORS, fmt, post } from "../api";
import { useLive, useLiveFetch } from "../live";
import { LEVEL_COLOR, LevelTag, Notice, Section, Sheet } from "../components/bits";

function required(w: WindowSummary, min: number) {
  return Math.max(1, Math.min(min, w.n_applicable || 3));
}

function Votes({ w }: { w: WindowSummary }) {
  return (
    <span className="inline-flex gap-1.5" role="img" aria-label={`${w.n_agreeing} of ${w.n_applicable || 3} methods agree`}>
      {DETECTORS.map((d: Detector) => {
        const can = !w.applicable.length || w.applicable.includes(d);
        const level = w.levels[d];
        return (
          <span
            key={d}
            title={`${DETECTOR_NAMES[d]}: ${level}${can ? "" : " (cannot see the changed features)"}`}
            className="inline-flex h-6 min-w-9 items-center justify-center rounded px-1 text-[11px] font-semibold"
            style={{
              background: level === "none" ? "transparent" : LEVEL_COLOR[level],
              color: level === "none" ? (can ? "var(--color-ink-soft)" : "var(--color-rule)") : "white",
              border: `1.5px ${can ? "solid" : "dashed"} ${level === "none" ? "var(--color-rule)" : LEVEL_COLOR[level]}`,
            }}
          >
            {d === "wasserstein" ? "W" : DETECTOR_NAMES[d]}
          </span>
        );
      })}
    </span>
  );
}

export function Decisions() {
  const { status, windows, events } = useLive();
  const { data: models } = useLiveFetch<Models>("/api/models");
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: string } | null>(null);
  if (!status) return null;
  const req = status.policy.required;
  const act = async (path: string, body?: unknown, ok?: string) => {
    try {
      await post(path, body);
      setMsg(ok ? { tone: "info", text: ok } : null);
    } catch (e) {
      setMsg({ tone: "error", text: (e as Error).message });
    }
  };

  // replay the policy over the windows to show streaks and cooldowns as they were
  const triggers = new Map<number, string>();
  events.forEach((e) => {
    if (e.window_id && ["retrain_triggered", "cooldown", "drift_detected"].includes(e.type)) triggers.set(e.window_id, e.type);
  });
  // windows that arrived while a retraining cycle was already under way
  const busy = new Set<number>();
  let open: number | null = null;
  events.forEach((e) => {
    if (e.type === "retrain_triggered" && e.window_id) open = e.window_id;
    if (["kept", "verify_passed", "rolled_back"].includes(e.type) && open != null && e.window_id) {
      for (let k = open + 1; k <= e.window_id; k++) busy.add(k);
      open = null;
    }
  });
  if (open != null && status.stage !== "watching") {
    windows.forEach((w) => { if (w.id > (open as number)) busy.add(w.id); });
  }
  let streak = 0;
  const rows = windows.slice(-30).map((w) => {
    const need = required(w, req.min_agreeing);
    const ok = w.severity !== "none" && w.n_agreeing >= need;
    streak = ok ? streak + 1 : 0;
    return { w, need, ok, streak, event: triggers.get(w.id) };
  });
  const hb = status.heartbeats.retrain;

  return (
    <>
      <div className="max-w-[72ch]">
        <h1 className="text-[1.75rem] font-semibold">Why the system did or did not retrain</h1>
        <p className="mt-2 text-ink-soft">
          Retraining starts on one high-severity window, or on {req.medium_streak} medium windows in
          a row, but only when enough of the methods that can see the change agree: {req.min_agreeing},
          or 1 when only PSI can see it (categorical features). It then waits for{" "}
          {fmt.int(req.min_labeled_rows)} labelled rows. After any attempt it waits{" "}
          {req.cooldown_after_attempt} windows; after a rollback, {req.cooldown_after_rollback}.
        </p>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <Sheet>
          <h2 className="text-lg font-semibold">Right now</h2>
          <p className="mt-2 text-[1.02rem]">{status.policy.last_reason}</p>
          <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
            <div>
              <dt className="text-ink-soft">Stage</dt>
              <dd className="font-semibold capitalize">{status.stage}</dd>
            </div>
            <div>
              <dt className="text-ink-soft">Streak</dt>
              <dd className="font-semibold">{status.policy.streak} of {req.medium_streak}</dd>
            </div>
            <div>
              <dt className="text-ink-soft">Cooldown</dt>
              <dd className="font-semibold">
                {status.policy.cooldown_until > status.policy.last_window
                  ? `until window ${status.policy.cooldown_until}`
                  : "none"}
              </dd>
            </div>
            <div>
              <dt className="text-ink-soft">Attempts</dt>
              <dd className="font-semibold">{status.policy.attempts}</dd>
            </div>
          </dl>
          {status.progress && status.stage !== "watching" && (
            <div className="mt-4">
              <div className="mb-1 text-sm">
                {status.progress.verifying ? "Live check" : "Labelled rows since drift began"}:{" "}
                {fmt.int(status.progress.have)} of {fmt.int(status.progress.need)}
              </div>
              <div className="h-2.5 rounded-full bg-rule">
                <div
                  className="h-2.5 rounded-full bg-flow transition-[width] duration-700"
                  style={{ width: `${Math.min(100, (100 * status.progress.have) / status.progress.need)}%` }}
                />
              </div>
            </div>
          )}
        </Sheet>
        <Sheet>
          <h2 className="text-lg font-semibold">Controls</h2>
          <p className="mt-2 flex items-center gap-2 text-sm">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: hb.alive ? "var(--color-flow)" : "var(--color-high)" }} />
            {hb.alive
              ? `Retrain worker alive (last heartbeat ${hb.age_s} s ago)`
              : "The retrain worker is not answering. Check `docker compose ps`."}
          </p>
          <label className="mt-4 flex items-center gap-3 text-sm">
            <input
              type="checkbox"
              className="h-4 w-4 accent-ink"
              checked={status.auto_retrain}
              onChange={(e) => act("/api/actions/auto", { enabled: e.target.checked })}
            />
            Retrain automatically when the policy triggers
          </label>
          <fieldset className="mt-4 text-sm">
            <legend className="mb-1 text-ink-soft">Retraining recipe</legend>
            {[
              ["standard", "Standard: recent rows weighted 5x, plus 5,000 older rows"],
              ["strong", "Strong: recent rows weighted 15x, plus 2,000 older rows"],
            ].map(([name, label]) => (
              <label key={name} className="flex items-center gap-2 py-0.5">
                <input
                  type="radio"
                  name="recipe"
                  className="accent-ink"
                  checked={status.recipe === name}
                  onChange={() => act("/api/actions/recipe", { name })}
                />
                {label}
              </label>
            ))}
          </fieldset>
          <div className="mt-4 flex flex-wrap gap-3">
            <button className="btn" onClick={() => act("/api/actions/retrain", undefined, "Retrain requested. Watch the loop on the Loop page.")}>
              Retrain now
            </button>
            <button className="btn btn-danger" onClick={() => act("/api/actions/rollback", undefined, "Rollback requested.")}>
              Roll back to the previous model
            </button>
          </div>
          {msg && <div className="mt-3"><Notice tone={msg.tone}>{msg.text}</Notice></div>}
        </Sheet>
      </div>

      <Section
        title="Window by window"
        intro="Each row shows the three votes, how many were needed, and what the policy did. Dashed votes are methods that cannot see the changed features."
      >
        {rows.length ? (
          <Sheet className="overflow-x-auto">
            <table className="plain">
              <thead>
                <tr>
                  <th>Window</th>
                  <th>Severity</th>
                  <th>Votes</th>
                  <th>Agree</th>
                  <th>Streak</th>
                  <th>Policy</th>
                </tr>
              </thead>
              <tbody>
                {[...rows].reverse().map(({ w, need, ok, streak: s, event }) => (
                  <tr key={w.id}>
                    <td className="font-semibold">{w.id}</td>
                    <td><LevelTag level={w.severity} /></td>
                    <td><Votes w={w} /></td>
                    <td>
                      {w.n_agreeing} of {w.n_applicable || 3}{" "}
                      <span className="text-ink-soft">(need {need})</span>
                    </td>
                    <td>
                      <span className="inline-flex gap-1" role="img" aria-label={`streak ${s} of ${req.medium_streak}`}>
                        {Array.from({ length: req.medium_streak }, (_, k) => (
                          <span key={k} className="h-2.5 w-2.5 rounded-full border border-medium" style={{ background: k < s ? "var(--color-medium)" : "transparent" }} />
                        ))}
                      </span>
                    </td>
                    <td className="text-sm">
                      {event === "retrain_triggered"
                        ? <span className="font-semibold text-high">Triggered retraining</span>
                        : busy.has(w.id)
                          ? <span className="text-ink-soft">Retraining already under way</span>
                        : event === "cooldown"
                          ? <span className="text-ink-soft">Cooling down</span>
                          : ok
                            ? "Counts towards the streak"
                            : w.severity === "none"
                              ? <span className="text-ink-soft">No meaningful change</span>
                              : <span className="text-ink-soft">Too few methods agree</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Sheet>
        ) : (
          <Notice tone="empty">No windows yet. Run the guided demo from the Loop page.</Notice>
        )}
      </Section>

      <Section title="Retraining attempts" intro="Champion and challenger are scored on the same newest 20% of post-drift rows, which the challenger never trained on.">
        {models?.attempts.length ? (
          <Sheet className="overflow-x-auto">
            <table className="plain">
              <thead>
                <tr>
                  <th>When</th><th>Champion F1</th><th>Challenger F1</th><th>Gain</th><th>Verdict</th><th>Live check</th>
                </tr>
              </thead>
              <tbody>
                {[...models.attempts].reverse().map((a) => (
                  <tr key={a.ts}>
                    <td>Window {a.window}{a.manual ? " (manual)" : ""}</td>
                    <td>v{a.champion}: {fmt.f1(a.champion_f1)}</td>
                    <td>v{a.challenger}: {fmt.f1(a.challenger_f1)}</td>
                    <td style={{ color: a.gain >= 0.01 ? "var(--color-flow)" : "var(--color-high)" }}>{a.gain >= 0 ? "+" : ""}{a.gain.toFixed(3)}</td>
                    <td>{a.reason}</td>
                    <td>
                      {a.live_check
                        ? `v${a.live_check.new_version} ${fmt.f1(a.live_check.new_f1)} vs v${a.live_check.old_version} ${fmt.f1(a.live_check.old_f1)}`
                        : a.promote ? "Waiting for labels" : "Not needed"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-3 text-xs text-ink-soft">
              The validation slice is about 800 rows. On that many rows F1 moves by roughly ±0.03
              from sampling alone, more than the +0.01 gate, so a promoted model can still be worse
              live. That is why every promotion is checked again on fresh labels and rolled back if it loses.
            </p>
          </Sheet>
        ) : (
          <Notice tone="empty">No attempts yet. One starts once the policy triggers and enough labels have arrived.</Notice>
        )}
      </Section>
    </>
  );
}

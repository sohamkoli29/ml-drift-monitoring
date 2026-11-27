import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { post } from "../api";
import type { Models } from "../api";
import { useLive, useLiveFetch } from "../live";
import { LoopCircuit } from "../components/LoopCircuit";
import { Timeline } from "../components/Timeline";
import { Logbook } from "../components/Logbook";
import { LevelTag, Notice, Section, Sheet } from "../components/bits";
import { ResetButton } from "../components/ResetButton";

const SPEEDS = [
  { label: "Slow (about 3 minutes)", value: 7 },
  { label: "Normal (about 2 minutes)", value: 4 },
  { label: "Fast (about 1 minute)", value: 2 },
];

export function Home() {
  const { status, windows, events, refresh } = useLive();
  const { data: models } = useLiveFetch<Models>("/api/models");
  const [speed, setSpeed] = useState(4);
  const [err, setErr] = useState<string | null>(null);
  const navigate = useNavigate();

  if (!status) return <p className="text-ink-soft">Connecting to the gateway…</p>;
  const demoRunning = status.job?.kind === "demo" && status.job.status === "running";
  const narration = [...events].reverse().find((e) => e.type !== "window_analysed");
  const latest = windows[windows.length - 1];

  const start = async () => {
    setErr(null);
    try {
      await post("/api/demo/start", { interval: speed });
      refresh();
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  const stop = () => post("/api/demo/stop").catch((e) => setErr((e as Error).message));

  return (
    <>
      <div className="mb-4 max-w-[72ch]">
        <h1 className="text-[1.75rem] leading-tight font-semibold">
          A model that notices when the world changes, retrains itself, and checks its own work
        </h1>
        <p className="mt-2 text-ink-soft">
          Every 1,000 predictions, three methods compare the live data with the data the model was
          trained on. When enough of them agree that it changed, the system collects labelled
          examples, trains a challenger, keeps it only if it is clearly better, and rolls back if
          it disappoints on live data.
        </p>
      </div>

      <Sheet className="relative">
        <LoopCircuit status={status} events={events} attempts={models?.attempts ?? []} />
        <div
          className="mt-3 flex min-h-12 items-start gap-3 rounded-md bg-paper px-4 py-3"
          aria-live="polite"
        >
          <span className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full bg-live" aria-hidden />
          <p className="text-[1.02rem]">
            {narration?.caption ?? "The loop is idle. Run the guided demo to see it work end to end."}
          </p>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          {demoRunning ? (
            <>
              <button className="btn btn-primary" onClick={stop}>Stop the demo</button>
              <span className="text-sm text-ink-soft">
                {status.job?.message || "Starting…"} Window {status.job?.sent_windows ?? 0} of {status.job?.total_windows}.
              </span>
            </>
          ) : (
            <>
              <button className="btn btn-primary" onClick={start} disabled={!status.serving.ok}>
                Run the guided demo
              </button>
              <label className="flex items-center gap-2 text-sm">
                Speed
                <select className="field" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                  {SPEEDS.map((s) => (
                    <option key={s.value} value={s.value}>{s.label}</option>
                  ))}
                </select>
              </label>
              <span className="text-sm text-ink-soft">
                {status.serving.ok
                  ? "Starts from a clean state: 6 normal windows, then the data and the labels change."
                  : "The model service is not answering, so the demo cannot start. It usually returns within seconds; otherwise check `docker compose ps`."}
              </span>
            </>
          )}
          <span className="ml-auto"><ResetButton /></span>
        </div>
        {err && <div className="mt-3"><Notice tone="error">{err}</Notice></div>}
      </Sheet>

      <Section
        title="Every window so far"
        intro="Top row: drift severity of each 1,000-row window (select one to see how it was measured). Middle: which model version served it. Bottom: live F1 once the true labels arrived."
      >
        <Sheet>
          <Timeline windows={windows} events={events} onSelect={(id) => navigate(`/explain?window=${id}`)} />
        </Sheet>
      </Section>

      <div className="mt-10 grid gap-8 lg:grid-cols-[1.25fr_1fr]">
        <div>
          <h2 className="mb-3 text-xl font-semibold">What happened</h2>
          <Logbook events={events} />
        </div>
        <div>
          <h2 className="mb-3 text-xl font-semibold">The latest window in plain words</h2>
          {latest ? (
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <span className="font-semibold">Window {latest.id}</span>
                <LevelTag level={latest.severity} />
                <span className="text-sm text-ink-soft">
                  {latest.n_agreeing} of {latest.n_applicable || 3} methods agree
                </span>
              </div>
              <ul className="space-y-1.5 text-sm">
                {latest.top_features.map((t) => (
                  <li key={t.feature}>
                    <span className="font-semibold">{t.feature.replace(/_/g, " ")}</span>{" "}
                    <span className="text-ink-soft">(PSI {t.psi.toFixed(3)}):</span> {t.text}.
                  </li>
                ))}
              </ul>
              {latest.prediction_psi && (
                <p className="text-sm text-ink-soft">
                  The model's own predictions shifted by PSI {latest.prediction_psi.value.toFixed(3)}
                  {latest.prediction_psi.flagged ? ", worth a look." : "."} This is shown for context; it does not vote.
                </p>
              )}
            </div>
          ) : (
            <p className="text-sm text-ink-soft">No window yet.</p>
          )}
          <h3 className="mt-6 mb-2 font-semibold">What this system cannot do</h3>
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink-soft">
            {status.limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </div>
      </div>
    </>
  );
}

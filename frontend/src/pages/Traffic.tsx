import { useState } from "react";
import { scaleLinear } from "d3-scale";
import type { Scenario, Traffic as TrafficData } from "../api";
import { fmt, post } from "../api";
import { useLive, useLiveFetch } from "../live";
import { versionColor } from "../components/Timeline";
import { Notice, Section, Sheet } from "../components/bits";

const SAMPLE: Record<string, string | number | null> = {
  age: 42, education_num: 13, capital_gain: 0, capital_loss: 0, hours_per_week: 45,
  workclass: "Private", education: "Bachelors", marital_status: "Married-civ-spouse",
  occupation: "Exec-managerial", relationship: "Husband", race: "White", sex: "Male",
  native_country: "United-States",
};
const SLIDERS = [
  { feature: "age", label: "Age", type: "shift_std" },
  { feature: "hours_per_week", label: "Hours per week", type: "shift_std" },
  { feature: "education_num", label: "Years of education", type: "shift_std" },
  { feature: "capital_gain", label: "Capital gain", type: "shift_std" },
] as const;

function Rate({ data }: { data: TrafficData }) {
  const W = 760;
  const H = 150;
  const pts = data.timeline;
  if (!pts.length) return <p className="text-sm text-ink-soft">No requests in the last 10 minutes.</p>;
  const now = Date.now() / 1000;
  const x = scaleLinear().domain([now - 600, now]).range([40, W - 10]);
  const y = scaleLinear().domain([0, Math.max(...pts.map((p) => p.rows / 5), 1)]).nice().range([H - 22, 8]);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Rows scored per second over the last 10 minutes">
      {y.ticks(3).map((v) => (
        <g key={v}>
          <line x1={40} x2={W - 10} y1={y(v)} y2={y(v)} stroke="var(--color-rule)" strokeWidth={0.8} />
          <text x={34} y={y(v) + 4} fontSize={11} textAnchor="end" fill="var(--color-ref)">{fmt.int(v)}</text>
        </g>
      ))}
      {pts.map((p) => (
        <rect key={p.t} x={x(p.t)} y={y(p.rows / 5)} width={Math.max(2, x(p.t + 5) - x(p.t) - 1)} height={H - 22 - y(p.rows / 5)} fill="var(--color-live)" />
      ))}
      <text x={40} y={H - 4} fontSize={11} fill="var(--color-ref)">10 minutes ago</text>
      <text x={W - 10} y={H - 4} fontSize={11} textAnchor="end" fill="var(--color-ref)">now</text>
    </svg>
  );
}

export function Traffic() {
  const { status } = useLive();
  const { data } = useLiveFetch<TrafficData>("/api/traffic?seconds=60");
  const { data: scenarios } = useLiveFetch<Scenario[]>("/api/scenarios", []);
  const [scenario, setScenario] = useState("sudden_concept_strong");
  const [seed, setSeed] = useState(200);
  const [interval, setIntervalS] = useState(2);
  const [strength, setStrength] = useState(1);
  const [file, setFile] = useState<File | null>(null);
  const [shifts, setShifts] = useState<Record<string, number>>({});
  const [record, setRecord] = useState(SAMPLE);
  const [answer, setAnswer] = useState<{ prediction: number; probability: number; model_version: string } | null>(null);
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: string } | null>(null);
  const job = status?.job;
  const running = job?.status === "running";
  const fail = (e: unknown) => setMsg({ tone: "error", text: (e as Error).message });
  const chosen = scenarios?.find((s) => s.name === scenario);

  const startScenario = () =>
    post("/api/traffic/scenario", { scenario, seed, interval, strength: strength === 1 ? null : strength })
      .then(() => setMsg(null), fail);
  const sendCsv = () => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    form.append("interval", String(interval));
    const effects = Object.entries(shifts)
      .filter(([, v]) => v !== 0)
      .map(([feature, amount]) => ({ type: "shift_std", feature, amount }));
    form.append("effects", JSON.stringify(effects));
    post<{ rows: number; labels: boolean; note: string | null }>("/api/traffic/upload", form).then(
      (r) => setMsg({ tone: "info", text: `Sending ${fmt.int(r.rows)} rows${r.labels ? " with their income labels" : " without labels (no live F1 for these)"}. ${r.note ?? ""}` }),
      fail,
    );
  };
  const tryOne = () =>
    post<{ prediction: number; probability: number; model_version: string }>("/api/predict", record).then(setAnswer, fail);

  return (
    <>
      <div className="max-w-[72ch]">
        <h1 className="text-[1.75rem] font-semibold">Traffic</h1>
        <p className="mt-2 text-ink-soft">
          What the inference API is doing, and three ways to send it data from the browser: replay
          a drift scenario, upload your own CSV, or score a single person.
        </p>
      </div>

      {data && (
        <div className="mt-5 grid gap-6 lg:grid-cols-[1.6fr_1fr]">
          <Sheet>
            <h2 className="mb-2 font-semibold">Rows scored per second</h2>
            <Rate data={data} />
          </Sheet>
          <Sheet>
            <h2 className="mb-3 font-semibold">Last 60 seconds</h2>
            <dl className="grid grid-cols-2 gap-y-3 text-sm">
              <dt className="text-ink-soft">Rows</dt><dd className="font-semibold">{fmt.int(data.rows)}</dd>
              <dt className="text-ink-soft">Rate</dt><dd className="font-semibold">{fmt.num(data.rows_per_s, 1)} per second</dd>
              <dt className="text-ink-soft">Latency p50</dt><dd className="font-semibold">{fmt.num(data.p50_ms, 3)} ms per row</dd>
              <dt className="text-ink-soft">Latency p95</dt><dd className="font-semibold">{fmt.num(data.p95_ms, 3)} ms per row</dd>
              <dt className="text-ink-soft">Latency p99</dt><dd className="font-semibold">{fmt.num(data.p99_ms, 3)} ms per row</dd>
            </dl>
            <h3 className="mt-5 mb-2 text-sm font-semibold">All rows by serving model</h3>
            <div className="flex h-3 overflow-hidden rounded-full bg-rule">
              {Object.entries(data.by_model_version).map(([v, n]) => (
                <div key={v} title={`v${v}: ${fmt.int(n)} rows`} style={{ width: `${(100 * n) / Math.max(1, Object.values(data.by_model_version).reduce((a, b) => a + b, 0))}%`, background: versionColor(v) }} />
              ))}
            </div>
            <p className="mt-1 text-xs text-ink-soft">
              {Object.entries(data.by_model_version).map(([v, n]) => `v${v}: ${fmt.int(n)}`).join(", ") || "No rows yet."}
            </p>
            <p className="mt-3 text-xs text-ink-soft">Batch latency is the batch time divided by its rows.</p>
          </Sheet>
        </div>
      )}

      {job && (
        <div className="mt-5">
          <Notice tone={job.status === "failed" ? "error" : "info"}>
            <div className="flex flex-wrap items-center gap-3">
              <span><b>{job.title}</b>: {job.message || "starting…"}</span>
              {running && <button className="btn" onClick={() => post("/api/traffic/stop").catch(fail)}>Stop sending</button>}
            </div>
            <div className="mt-2 h-2 rounded-full bg-sheet">
              <div className="h-2 rounded-full bg-live transition-[width] duration-500" style={{ width: `${(100 * job.sent_windows) / Math.max(1, job.total_windows)}%` }} />
            </div>
          </Notice>
        </div>
      )}
      {msg && <div className="mt-4"><Notice tone={msg.tone}>{msg.text}</Notice></div>}

      <Section title="Replay a drift scenario" intro="Production rows the model has never seen, sent in windows of 1,000 with the drift switched on part-way through.">
        <Sheet>
          <div className="grid gap-4 md:grid-cols-2">
            <label className="text-sm">
              <span className="mb-1 block text-ink-soft">Scenario</span>
              <select className="field w-full" value={scenario} onChange={(e) => setScenario(e.target.value)}>
                {scenarios?.map((s) => <option key={s.name} value={s.name}>{s.name.replace(/_/g, " ")}</option>)}
              </select>
            </label>
            <div className="grid grid-cols-3 gap-3 text-sm">
              <label><span className="mb-1 block text-ink-soft">Seed</span>
                <input type="number" className="field w-full" value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
              <label><span className="mb-1 block text-ink-soft">Seconds apart</span>
                <input type="number" min={0} step={0.5} className="field w-full" value={interval} onChange={(e) => setIntervalS(Number(e.target.value))} /></label>
              <label><span className="mb-1 block text-ink-soft">Strength</span>
                <input type="number" min={0} max={3} step={0.05} className="field w-full" value={strength} onChange={(e) => setStrength(Number(e.target.value))} /></label>
            </div>
          </div>
          {chosen && <p className="mt-3 max-w-[72ch] text-sm text-ink-soft">{chosen.description}</p>}
          <button className="btn btn-primary mt-4" onClick={startScenario} disabled={running}>Send this scenario</button>
        </Sheet>
      </Section>

      <Section title="Upload a CSV" intro="Columns named like the Adult dataset (age, workclass, education, ...). An optional income column (>50K or <=50K, or 1/0) is sent as the true label. Move a slider to add drift before sending.">
        <Sheet>
          <input type="file" accept=".csv" aria-label="CSV file with Adult columns" className="text-sm" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            {SLIDERS.map((s) => (
              <label key={s.feature} className="text-sm">
                <span className="flex justify-between">
                  <span>{s.label}</span>
                  <span className="text-ink-soft">{(shifts[s.feature] ?? 0) === 0 ? "unchanged" : `${(shifts[s.feature] > 0 ? "+" : "")}${shifts[s.feature].toFixed(2)} std`}</span>
                </span>
                <input type="range" min={-1.5} max={1.5} step={0.05} value={shifts[s.feature] ?? 0} className="w-full accent-ink"
                  onChange={(e) => setShifts({ ...shifts, [s.feature]: Number(e.target.value) })} />
              </label>
            ))}
          </div>
          <button className="btn btn-primary mt-4" onClick={sendCsv} disabled={!file || running}>Send the CSV</button>
        </Sheet>
      </Section>

      <Section title="Score one person">
        <Sheet>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(record).map(([k, v]) => (
              <label key={k} className="text-sm">
                <span className="mb-1 block text-ink-soft">{fmt.feature(k)}</span>
                <input className="field w-full" value={v ?? ""} onChange={(e) => {
                  const raw = e.target.value;
                  const numeric = typeof SAMPLE[k] === "number";
                  setRecord({ ...record, [k]: raw === "" ? null : numeric ? Number(raw) : raw });
                }} />
              </label>
            ))}
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-4">
            <button className="btn btn-primary" onClick={tryOne}>Score this person</button>
            {answer && (
              <p className="text-[1.02rem]">
                Model v{answer.model_version} says{" "}
                <b>{answer.prediction ? "over 50K" : "50K or less"}</b> (probability of over 50K:{" "}
                {fmt.pct(answer.probability)}). This row is logged like any other.
              </p>
            )}
          </div>
        </Sheet>
      </Section>
    </>
  );
}

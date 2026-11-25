import { useState } from "react";
import type { Models as ModelsData } from "../api";
import { fmt, post } from "../api";
import { useLive, useLiveFetch } from "../live";
import { versionColor } from "../components/Timeline";
import { Notice, Section, Sheet } from "../components/bits";

const ALIAS_HELP: Record<string, string> = {
  champion: "serving now",
  previous: "fallback for rollback",
  challenger: "latest candidate",
};

export function Models() {
  const { status } = useLive();
  const { data, error } = useLiveFetch<ModelsData>("/api/models");
  const [file, setFile] = useState<File | null>(null);
  const [serve, setServe] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ tone: "info" | "error"; text: string; problems?: string[] } | null>(null);

  const upload = async () => {
    if (!file) return;
    setBusy(true);
    setMsg(null);
    const form = new FormData();
    form.append("file", file);
    form.append("serve", serve ? "true" : "false");
    try {
      const r = await post<{ version: string; holdout_f1: number }>("/api/models/upload", form);
      setMsg({ tone: "info", text: `Registered as v${r.version} with holdout F1 ${r.holdout_f1.toFixed(3)}${serve ? ", now serving." : "."}` });
    } catch (e) {
      const err = e as Error & { detail?: { problems?: string[] } };
      setMsg({ tone: "error", text: err.message, problems: err.detail?.problems });
    } finally {
      setBusy(false);
    }
  };
  const rollback = () =>
    post("/api/actions/rollback").then(
      () => setMsg({ tone: "info", text: "Rollback requested; it happens within a couple of seconds." }),
      (e) => setMsg({ tone: "error", text: (e as Error).message }),
    );

  return (
    <>
      <div className="max-w-[72ch]">
        <h1 className="text-[1.75rem] font-semibold">Models</h1>
        <p className="mt-2 text-ink-soft">
          Every model the system trained or received, straight from the MLflow registry. Three
          labels move between versions: <b>champion</b> is serving, <b>previous</b> is the fallback,
          and <b>challenger</b> is the latest candidate.
        </p>
      </div>

      <Sheet className="mt-5">
        <div className="flex flex-wrap items-center gap-x-8 gap-y-2">
          <div>
            <div className="text-sm text-ink-soft">Serving</div>
            <div className="text-2xl font-semibold">
              {status?.serving.ok ? `v${status.serving.model_version}` : "offline"}
            </div>
          </div>
          <div>
            <div className="text-sm text-ink-soft">Algorithm</div>
            <div className="font-semibold">{status?.serving.algorithm ?? "–"}</div>
          </div>
          <div className="ml-auto">
            <button className="btn btn-danger" onClick={rollback}>Roll back to the previous model</button>
          </div>
        </div>
      </Sheet>

      {error && <div className="mt-4"><Notice tone="error">{error}</Notice></div>}

      <Section title="Registry">
        <Sheet className="overflow-x-auto">
          {data?.versions.length ? (
            <table className="plain">
              <thead>
                <tr>
                  <th>Version</th><th>Labels</th><th>Where it came from</th><th>Algorithm</th><th>F1</th><th>Registered</th>
                </tr>
              </thead>
              <tbody>
                {[...data.versions].reverse().map((v) => {
                  const f1 = v.metrics.holdout_f1 ?? v.metrics.validation_f1;
                  return (
                    <tr key={v.version}>
                      <td>
                        <span className="inline-flex items-center gap-2 font-semibold">
                          <span className="h-3 w-3 rounded-sm" style={{ background: versionColor(v.version) }} />
                          v{v.version}
                        </span>
                      </td>
                      <td>
                        <div className="flex flex-wrap gap-1.5">
                          {v.aliases.map((a) => (
                            <span key={a} title={ALIAS_HELP[a]} className={`rounded-full px-2 py-0.5 text-xs font-semibold ${a === "champion" ? "bg-ink text-sheet" : "border border-ink-soft text-ink-soft"}`}>
                              {a}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="text-sm">
                        {v.tags.role === "initial" ? "First model, trained on the reference split" :
                          v.tags.role === "uploaded" ? "Uploaded from the app" :
                          v.tags.role === "challenger" ? `Retrained on ${v.tags.trained_on ?? "recent rows"}` : v.tags.role ?? "–"}
                      </td>
                      <td className="text-sm">{v.tags.algorithm ?? "–"}</td>
                      <td>
                        {fmt.f1(f1)}{" "}
                        <span className="text-xs text-ink-soft">{v.metrics.holdout_f1 != null ? "holdout" : v.metrics.validation_f1 != null ? "post-drift validation" : ""}</span>
                      </td>
                      <td className="text-sm text-ink-soft">{v.created_ms ? new Date(v.created_ms).toLocaleString() : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <p className="text-sm text-ink-soft">The registry is empty or not reachable yet.</p>
          )}
          <p className="mt-3 text-xs text-ink-soft">
            Holdout F1 is measured on the untouched 20% split; retrained models report F1 on recent
            post-drift rows instead, so the two columns are not directly comparable.
          </p>
        </Sheet>
      </Section>

      <Section title="History" intro="Promotions, rollbacks and uploads in order.">
        <Sheet>
          {data?.history.length ? (
            <ol className="space-y-2 text-sm">
              {data.history.slice(-20).reverse().map((h) => (
                <li key={h.id} className="grid grid-cols-[12.5rem_1fr] gap-3">
                  <span className="text-ink-soft">{new Date(h.ts * 1000).toLocaleString()}</span>
                  <span>{h.caption}</span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-ink-soft">Nothing yet.</p>
          )}
        </Sheet>
      </Section>

      <Section
        title="Upload a model"
        intro="A scikit-learn pipeline saved with joblib.dump that takes the 13 raw Adult columns and has predict_proba. It is checked on 20 sample rows before it is registered."
      >
        <Sheet>
          <Notice>
            Only upload files you made yourself. Loading a joblib file runs code from it, so a
            file from someone else could do anything the server can.
          </Notice>
          <div className="mt-4 flex flex-wrap items-center gap-4">
            <input type="file" accept=".joblib,.pkl" aria-label="Model file (.joblib)" onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="text-sm" />
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" className="accent-ink" checked={serve} onChange={(e) => setServe(e.target.checked)} />
              Serve it straight away
            </label>
            <button className="btn btn-primary" onClick={upload} disabled={!file || busy}>
              {busy ? "Checking…" : "Check and register"}
            </button>
          </div>
          {msg && (
            <div className="mt-4">
              <Notice tone={msg.tone}>
                {msg.text}
                {msg.problems && (
                  <ul className="mt-1 list-disc pl-5">
                    {msg.problems.map((p) => <li key={p}>{p}</li>)}
                  </ul>
                )}
              </Notice>
            </div>
          )}
        </Sheet>
      </Section>
    </>
  );
}

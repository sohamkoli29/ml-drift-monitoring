import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { FeatureDetail, HeatGrid as Grid } from "../api";
import { DETECTOR_NAMES, DETECTORS, fmt } from "../api";
import { useLive, useLiveFetch } from "../live";
import { HeatGrid } from "../components/HeatGrid";
import { Timeline } from "../components/Timeline";
import { LevelTag, Notice, Section, Sheet } from "../components/bits";
import { PsiExplainer } from "../explainers/PsiExplainer";
import { KsExplainer } from "../explainers/KsExplainer";
import { WassersteinExplainer } from "../explainers/WassersteinExplainer";

export function Explain() {
  const { status, windows, events } = useLive();
  const [params, setParams] = useSearchParams();
  const latestId = windows.length ? windows[windows.length - 1].id : null;
  const pinned = params.get("window");
  const windowId = pinned ? Number(pinned) : latestId;
  const current = windows.find((w) => w.id === windowId) ?? null;
  const [feature, setFeature] = useState(params.get("feature") ?? "age");

  // when following the latest window, start on its most-changed feature
  useEffect(() => {
    if (!params.get("feature") && current?.top_features[0]) setFeature(current.top_features[0].feature);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current?.id]);

  const { data: detail, error } = useLiveFetch<FeatureDetail>(
    windowId ? `/api/windows/${windowId}/features/${feature}` : null,
    [windowId, feature],
  );
  const { data: grid } = useLiveFetch<Grid>("/api/heatgrid?last=40");
  const pick = (w: number | null, f: string) => {
    const next = new URLSearchParams(params);
    if (w) next.set("window", String(w));
    next.set("feature", f);
    setParams(next, { replace: true });
    setFeature(f);
  };
  const animKey = `${windowId}-${feature}`;
  const numeric = status?.features.numeric ?? [];
  const categorical = status?.features.categorical ?? [];
  const isCat = categorical.includes(feature);
  const agree = useMemo(() => (detail ? DETECTORS.filter((d) => detail.scores[d]?.flagged) : []), [detail]);

  if (!windows.length)
    return (
      <Notice tone="empty">
        No window has been analysed yet. Go to Loop and run the guided demo, or send traffic from
        the Traffic page; each 1,000 predictions becomes one window.
      </Notice>
    );

  return (
    <>
      <div className="max-w-[72ch]">
        <h1 className="text-[1.75rem] font-semibold">How drift is measured</h1>
        <p className="mt-2 text-ink-soft">
          Each window of 1,000 live rows is compared feature by feature with the training data,
          using three different methods. The pictures below are drawn from the exact numbers the
          monitor computed for the selected window.
        </p>
      </div>

      <Sheet className="mt-5">
        <div className="mb-2 flex flex-wrap items-center gap-3 text-sm">
          <span className="font-semibold">Window {windowId}</span>
          {current && <LevelTag level={current.severity} />}
          {pinned ? (
            <button className="btn" onClick={() => { const n = new URLSearchParams(params); n.delete("window"); setParams(n); }}>
              Follow the latest window
            </button>
          ) : (
            <span className="text-ink-soft">Following the latest window as it arrives</span>
          )}
        </div>
        <Timeline windows={windows} events={events} selected={windowId} onSelect={(id) => pick(id, feature)} showF1={false} />
      </Sheet>

      <fieldset className="mt-6">
        <legend className="mb-2 font-semibold">Feature</legend>
        <div className="flex flex-wrap gap-2">
          {[...numeric, ...categorical].map((f) => {
            const flagged = !!current?.top_features.some((t) => t.feature === f && t.psi >= 0.1);
            const on = f === feature;
            return (
              <button
                key={f}
                onClick={() => pick(null, f)}
                aria-pressed={on}
                className={`rounded-full border-[1.5px] px-3 py-1 text-sm ${on ? "border-ink bg-ink text-sheet" : "border-rule bg-sheet hover:border-ink"}`}
              >
                {fmt.feature(f)}
                {categorical.includes(f) && <span className={on ? "text-sheet/70" : "text-ink-soft"}> (category)</span>}
                {flagged && !on && <span className="ml-1 text-high" aria-label="changed">●</span>}
              </button>
            );
          })}
        </div>
      </fieldset>

      {error && <div className="mt-4"><Notice tone="error">{error}</Notice></div>}

      {detail && (
        <>
          <div className="mt-6 flex flex-wrap items-baseline gap-x-6 gap-y-1">
            <h2 className="text-xl font-semibold">{fmt.feature(feature)} in window {windowId}</h2>
            <p className="text-sm text-ink-soft">
              {isCat
                ? "Categorical, so only PSI can measure it."
                : agree.length
                  ? `Flagged by ${agree.map((d) => DETECTOR_NAMES[d]).join(" and ")}.`
                  : "None of the three methods flag it."}
            </p>
          </div>
          <div className="mt-4 space-y-6">
            <Sheet>
              <h3 className="mb-1 text-lg font-semibold">Population Stability Index</h3>
              <p className="mb-3 text-sm text-ink-soft">How much the share of rows in each bin moved.</p>
              <PsiExplainer psi={detail.psi} categorical={isCat} animKey={animKey} />
            </Sheet>
            <Sheet>
              <h3 className="mb-1 text-lg font-semibold">Kolmogorov–Smirnov test</h3>
              <p className="mb-3 text-sm text-ink-soft">The largest gap between the two cumulative distributions.</p>
              {detail.ks ? (
                <KsExplainer ks={detail.ks} feature={feature} animKey={animKey} />
              ) : (
                <Notice tone="empty">{detail.not_applicable_reason}</Notice>
              )}
            </Sheet>
            <Sheet>
              <h3 className="mb-1 text-lg font-semibold">Wasserstein distance</h3>
              <p className="mb-3 text-sm text-ink-soft">How far the live rows would have to move to look like the reference.</p>
              {detail.wasserstein ? (
                <WassersteinExplainer w={detail.wasserstein} feature={feature} animKey={animKey} />
              ) : (
                <Notice tone="empty">{detail.not_applicable_reason}</Notice>
              )}
            </Sheet>
          </div>
        </>
      )}

      <Section
        title="All features, all methods, every window"
        intro="The same scores for the last 40 windows at a glance."
      >
        <Sheet>{grid && <HeatGrid grid={grid} selectedWindow={windowId} selectedFeature={feature} onPick={pick} />}</Sheet>
      </Section>
    </>
  );
}

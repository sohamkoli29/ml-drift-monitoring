// Experiment results. Filled in phase 9 from results/summary.json; until then it says so.
import { useLiveFetch } from "../live";
import { Notice } from "../components/bits";

export function Results() {
  const { data } = useLiveFetch<{ available: boolean; message?: string }>("/api/results", []);
  return (
    <>
      <h1 className="text-[1.75rem] font-semibold">Results</h1>
      <div className="mt-4">
        {data && !data.available && <Notice tone="empty">{data.message}</Notice>}
      </div>
    </>
  );
}

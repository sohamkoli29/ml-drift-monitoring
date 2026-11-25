import { useRef, useState } from "react";
import { post } from "../api";
import { useLive } from "../live";
import { Notice } from "./bits";

/** Reset with a confirmation dialog, since it deletes the run's history. */
export function ResetButton() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { refresh } = useLive();

  const confirm = async () => {
    setBusy(true);
    setErr(null);
    try {
      await post("/api/reset", { confirm: true });
      dialog.current?.close();
      refresh();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <button className="btn btn-danger" onClick={() => dialog.current?.showModal()}>
        Reset demo
      </button>
      <dialog ref={dialog} className="m-auto max-w-md rounded-lg border border-rule bg-sheet p-6 text-ink backdrop:bg-ink/40">
        <h2 className="text-lg font-semibold">Reset to a clean demo state?</h2>
        <p className="mt-2 text-sm text-ink-soft">
          This stops any traffic, deletes every logged prediction, window and event, and makes the
          first model (v1) the champion again. Registered model versions stay in the registry.
        </p>
        {err && <div className="mt-3"><Notice tone="error">{err}</Notice></div>}
        <div className="mt-5 flex justify-end gap-3">
          <button className="btn" onClick={() => dialog.current?.close()} disabled={busy}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={confirm} disabled={busy}>
            {busy ? "Resetting…" : "Reset"}
          </button>
        </div>
      </dialog>
    </>
  );
}

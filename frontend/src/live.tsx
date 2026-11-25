// One live connection for the whole app: a Server-Sent Events stream for loop events,
// plus light polling of status and windows. If the stream drops, polling carries on.
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { get } from "./api";
import type { LoopEvent, Status, WindowSummary } from "./api";

interface Live {
  status: Status | null;
  windows: WindowSummary[];
  events: LoopEvent[];
  connected: boolean;
  error: string | null;
  refresh: () => void;
  version: number; // bumps whenever new loop data arrives
}

const LiveContext = createContext<Live | null>(null);
const EVENT_LIMIT = 300;

export function LiveProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [windows, setWindows] = useState<WindowSummary[]>([]);
  const [events, setEvents] = useState<LoopEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const lastEvent = useRef(0);

  const loadStatus = useCallback(async () => {
    try {
      setStatus(await get<Status>("/api/status"));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  const loadWindows = useCallback(async () => {
    try {
      setWindows(await get<WindowSummary[]>("/api/windows?limit=2000"));
    } catch {
      /* status shows the error */
    }
  }, []);

  const loadEvents = useCallback(async () => {
    try {
      const all = await get<LoopEvent[]>("/api/events?limit=1000");
      const recent = all.slice(-EVENT_LIMIT);
      setEvents(recent);
      lastEvent.current = recent.length ? recent[recent.length - 1].id : 0;
    } catch {
      /* ignore */
    }
  }, []);

  const refresh = useCallback(() => {
    loadStatus();
    loadWindows();
    loadEvents();
    setVersion((v) => v + 1);
  }, [loadStatus, loadWindows, loadEvents]);

  useEffect(() => {
    refresh();
    const timer = setInterval(loadStatus, 2000);
    return () => clearInterval(timer);
  }, [refresh, loadStatus]);

  useEffect(() => {
    let source: EventSource | null = null;
    let fallback: ReturnType<typeof setInterval> | null = null;
    let closed = false;

    const onEvent = (msg: MessageEvent) => {
      const ev = JSON.parse(msg.data) as LoopEvent;
      if (ev.id <= lastEvent.current) return;
      lastEvent.current = ev.id;
      if (ev.type === "reset") {
        setEvents([ev]);
        setWindows([]);
      } else {
        setEvents((old) => [...old, ev].slice(-EVENT_LIMIT));
      }
      if (ev.type === "window_analysed" || ev.type === "reset") loadWindows();
      loadStatus();
      setVersion((v) => v + 1);
    };

    const open = () => {
      if (closed) return;
      source = new EventSource(`/api/stream?after=${lastEvent.current}`);
      source.onopen = () => {
        setConnected(true);
        if (fallback) {
          clearInterval(fallback);
          fallback = null;
        }
      };
      source.onmessage = onEvent;
      // Named events (event: window_analysed, ...) need their own listeners.
      const types = [
        "window_analysed", "drift_detected", "retrain_triggered", "collecting_labels",
        "training_started", "challenger_trained", "validation_result", "promoted", "kept",
        "reference_swapped", "verify_started", "verify_passed", "rolled_back",
        "rollback_failed", "cooldown", "reset", "reference_set", "demo_note",
        "manual_request", "setting_changed", "model_uploaded",
      ];
      types.forEach((t) => source!.addEventListener(t, onEvent as EventListener));
      source.onerror = () => {
        setConnected(false);
        if (!fallback) {
          fallback = setInterval(() => {
            loadWindows();
            loadEvents();
          }, 3000);
        }
      };
    };
    open();
    return () => {
      closed = true;
      source?.close();
      if (fallback) clearInterval(fallback);
    };
  }, [loadStatus, loadWindows, loadEvents]);

  return (
    <LiveContext.Provider value={{ status, windows, events, connected, error, refresh, version }}>
      {children}
    </LiveContext.Provider>
  );
}

export function useLive(): Live {
  const ctx = useContext(LiveContext);
  if (!ctx) throw new Error("useLive must be used inside LiveProvider");
  return ctx;
}

/** Fetch a JSON endpoint and refetch whenever live data changes. */
export function useLiveFetch<T>(path: string | null, deps: unknown[] = []) {
  const { version } = useLive();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!path) return;
    let cancelled = false;
    get<T>(path)
      .then((d) => {
        if (!cancelled) {
          setData(d);
          setError(null);
        }
      })
      .catch((e) => !cancelled && setError((e as Error).message));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, version, ...deps]);
  return { data, error };
}

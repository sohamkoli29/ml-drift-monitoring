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
  const lastWindowRef = useRef(0);
  const resync = useRef<(() => void) | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const st = await get<Status>("/api/status");
      setStatus(st);
      setError(null);
      // the server's history went backwards (volumes wiped): start over from scratch
      if (st.last_event_id < lastEvent.current) {
        lastEvent.current = 0;
        lastWindowRef.current = 0;
        setEvents([]);
        setWindows([]);
        resync.current?.();
      }
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  // Fetch only windows newer than the last one we have; a reset clears the list first.
  const lastWindow = lastWindowRef;
  const loadWindows = useCallback(async (full = false) => {
    try {
      const after = full ? 0 : lastWindow.current;
      const fresh = await get<WindowSummary[]>(`/api/windows?after=${after}&limit=2000`);
      if (full) {
        setWindows(fresh);
      } else if (fresh.length) {
        setWindows((old) => [...old.filter((w) => w.id <= after), ...fresh]);
      }
      if (full || fresh.length) lastWindow.current = fresh.length ? fresh[fresh.length - 1].id : after;
    } catch {
      /* status shows the error */
    }
  }, []);

  // live F1 of recent windows fills in as labels arrive, so refresh those occasionally
  const refreshRecent = useCallback(async () => {
    const from = Math.max(0, lastWindow.current - 30);
    try {
      const recent = await get<WindowSummary[]>(`/api/windows?after=${from}&limit=2000`);
      if (!recent.length) return;
      setWindows((old) => [...old.filter((w) => w.id <= from), ...recent]);
      lastWindow.current = recent[recent.length - 1].id;
    } catch {
      /* ignore */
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
    loadWindows(true);
    loadEvents();
    setVersion((v) => v + 1);
  }, [loadStatus, loadWindows, loadEvents]);
  resync.current = () => {
    loadWindows(true);
    loadEvents();
    setVersion((v) => v + 1);
  };

  useEffect(() => {
    refresh();
    const timer = setInterval(loadStatus, 2000);
    const recent = setInterval(refreshRecent, 5000);
    return () => {
      clearInterval(timer);
      clearInterval(recent);
    };
  }, [refresh, loadStatus, refreshRecent]);

  useEffect(() => {
    let source: EventSource | null = null;
    let fallback: ReturnType<typeof setInterval> | null = null;
    let closed = false;

    const onEvent = (msg: MessageEvent) => {
      const ev = JSON.parse(msg.data) as LoopEvent;
      if (ev.id <= lastEvent.current && ev.type !== "reset") return;
      lastEvent.current = ev.id;
      if (ev.type === "reset") {
        setEvents([ev]);
        setWindows([]);
        lastWindow.current = 0;
      } else {
        setEvents((old) => [...old, ev].slice(-EVENT_LIMIT));
      }
      if (ev.type === "window_analysed") loadWindows();
      if (ev.type === "reset") loadWindows(true);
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

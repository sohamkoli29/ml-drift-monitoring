import { useReducedMotion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";

/** Step an explanation through `count` phases whenever `key` changes.
 *  With reduced motion it jumps straight to the last phase. */
export function usePhases(key: string, count: number, stepMs = 900) {
  const reduce = useReducedMotion();
  const [phase, setPhase] = useState(reduce ? count - 1 : 0);
  const [run, setRun] = useState(0);

  useEffect(() => {
    if (reduce) {
      setPhase(count - 1);
      return;
    }
    setPhase(0);
    const timers = Array.from({ length: count - 1 }, (_, i) =>
      setTimeout(() => setPhase(i + 1), stepMs * (i + 1)),
    );
    return () => timers.forEach(clearTimeout);
  }, [key, count, stepMs, reduce, run]);

  const replay = useCallback(() => setRun((r) => r + 1), []);
  return { phase, replay, reduce: !!reduce };
}

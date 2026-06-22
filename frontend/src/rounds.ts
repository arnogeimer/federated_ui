import { useEffect } from "react";
import { useStore, type RoundRow } from "./store";

export function useRoundPolling(intervalMs = 1000) {
  const applyRounds = useStore((s) => s.applyRounds);
  const selectedRun = useStore((s) => s.selectedRun);

  useEffect(() => {
    let stopped = false;

    const tick = async () => {
      try {
        const res = await fetch(`/api/rounds?run=${encodeURIComponent(selectedRun)}`);
        if (!res.ok) return;
        const rows: RoundRow[] = await res.json();
        if (!stopped) applyRounds(rows);
      } catch {
        /* dev server not ready / fl.db missing — try again next tick */
      }
    };

    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      stopped = true;
      clearInterval(id);
    };
  }, [applyRounds, intervalMs, selectedRun]);
}

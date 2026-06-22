import { useEffect } from "react";
import { useStore } from "./store";

/** Drives the round-by-round animation: walks completed rounds in order, plays
 * each one at the timings stored in fl.db, waits for the slowest client before
 * advancing. */
export function useRoundAnimator() {
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      useStore.getState().advanceRound();
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
}

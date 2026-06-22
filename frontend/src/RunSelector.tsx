import { useEffect, useState } from "react";
import { useStore } from "./store";

export default function RunSelector() {
  const selectedRun = useStore((s) => s.selectedRun);
  const setSelectedRun = useStore((s) => s.setSelectedRun);
  const [runs, setRuns] = useState<string[]>([]);

  useEffect(() => {
    let stopped = false;
    const fetchRuns = async () => {
      try {
        const res = await fetch("/api/runs");
        if (!res.ok) return;
        const list: string[] = await res.json();
        if (stopped) return;
        setRuns(list);
        // If our currently selected run isn't actually available, jump to the
        // first one so the dropdown's displayed value matches store state and
        // onChange can fire on subsequent picks.
        if (list.length > 0 && !list.includes(useStore.getState().selectedRun)) {
          setSelectedRun(list[0]);
        }
      } catch {
        /* ignore */
      }
    };
    fetchRuns();
    const id = setInterval(fetchRuns, 5000);
    return () => {
      stopped = true;
      clearInterval(id);
    };
  }, [setSelectedRun]);

  return (
    <div className="glass px-3 py-2 text-sm flex items-center gap-2">
      <span className="text-[10px] uppercase tracking-wider text-slate-400">Run</span>
      <select
        className="bg-transparent border border-slate-700/60 rounded px-2 py-1 text-sm focus:outline-none focus:border-slate-500"
        value={selectedRun}
        onChange={(e) => setSelectedRun(e.target.value)}
      >
        {runs.length === 0 && <option value={selectedRun}>{selectedRun}</option>}
        {runs.map((r) => (
          <option key={r} value={r}>
            {r}
          </option>
        ))}
      </select>
    </div>
  );
}

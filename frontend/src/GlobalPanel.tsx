import { useStore } from "./store";

function Sparkline({ values, color }: { values: number[]; color: string }) {
  const w = 220, h = 48, pad = 4;
  if (values.length < 2) return <svg width={w} height={h} />;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const dx = (w - pad * 2) / (values.length - 1);
  const pts = values
    .map((v, i) => `${pad + i * dx},${h - pad - ((v - min) / span) * (h - pad * 2)}`)
    .join(" ");
  return (
    <svg width={w} height={h}>
      <polyline points={pts} fill="none" stroke={color} strokeWidth={1.5} />
    </svg>
  );
}

function fmtBytes(b: number): string {
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${b} B`;
}

export default function GlobalPanel() {
  const fullHistory = useStore((s) => s.history);
  const lastAnimated = useStore((s) => s.lastAnimatedRound);
  const clients = useStore((s) => s.clients);
  const roundsData = useStore((s) => s.roundsData);
  const modelBytes = useStore((s) => s.modelBytes);

  // only show what the animator has actually played, so the curve grows
  // round-by-round instead of jumping ahead to whatever's in fl.db
  const history = fullHistory.filter((h) => h.round <= lastAnimated);
  const g = history[history.length - 1] ?? { round: 0, accuracy: 0, loss: 0 };

  // Round time = max(down+compute+up) across this round's participants — same
  // formula the animator uses for `totalMs`. Average over finished rounds.
  // Total comms = participants * 2 transfers * model size, summed.
  let avgRoundMs: number | null = null;
  const finished: number[] = [];
  let totalParticipations = 0;
  for (const [rid, parts] of roundsData) {
    if (rid > lastAnimated) continue;
    finished.push(Math.max(...parts.map((c) => c.downloadMs + c.computeMs + c.uploadMs)));
    totalParticipations += parts.length;
  }
  if (finished.length) avgRoundMs = finished.reduce((a, b) => a + b, 0) / finished.length;
  const totalCommBytes = totalParticipations * 2 * modelBytes;

  return (
    <div className="glass p-4 w-[280px] text-sm">
      <h2 className="text-base font-semibold tracking-wide mb-3">Global model</h2>

      <div className="grid grid-cols-2 gap-2 mb-3">
        <Stat label="Round" value={g.round.toString()} />
        <Stat label="Avg round" value={avgRoundMs == null ? "—" : `${(avgRoundMs / 1000).toFixed(2)} s`} />
        <Stat label="Accuracy" value={g.accuracy.toFixed(3)} />
        <Stat label="Loss" value={g.loss.toFixed(3)} />
        <div className="col-span-2">
          <Stat label="Total comms" value={fmtBytes(totalCommBytes)} />
        </div>
      </div>

      <div className="mb-1 text-xs text-slate-400">Accuracy</div>
      <Sparkline values={history.map((h) => h.accuracy)} color="#5ad17a" />

      <div className="mt-4 pt-3 border-t border-slate-700/50 text-xs text-slate-400">
        {Object.keys(clients).length} clients
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-slate-400">{label}</div>
      <div className="text-base font-medium tabular-nums">{value}</div>
    </div>
  );
}

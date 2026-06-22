import { useStore } from "./store";

const fmt = (n: number | null, digits = 0, suffix = ""): string =>
  n == null ? "—" : `${n.toFixed(digits)}${suffix}`;

export default function ClientPanel() {
  const id = useStore((s) => s.selectedId);
  const client = useStore((s) => (id ? s.clients[id] : null));
  const select = useStore((s) => s.select);

  if (!client) return null;

  return (
    <div className="glass p-4 w-[300px] text-sm">
      <div className="flex items-start justify-between mb-3">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-slate-400">
            Client
          </div>
          <div className="font-mono text-base">{client.id}</div>
          <div className="text-xs text-slate-400">{client.city}</div>
        </div>
        <button
          onClick={() => select(null)}
          className="text-slate-400 hover:text-slate-100 text-lg leading-none"
          aria-label="close"
        >
          ×
        </button>
      </div>

      <div className="mb-3">
        <Field label="Hardware" value={client.hardware ?? "—"} mono />
      </div>

      <div className="grid grid-cols-2 gap-3">
        <Field label="Samples" value={client.samples == null ? "—" : client.samples.toLocaleString()} />
        <Field label="Local acc" value={fmt(client.local_acc, 3)} />
        <Field label="Last round" value={fmt(client.last_round_ms, 0, " ms")} />
      </div>
    </div>
  );
}

function Field({
  label,
  value,
  mono,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-slate-400">
        {label}
      </div>
      <div className={`text-sm ${mono ? "font-mono" : "tabular-nums"}`}>
        {value}
      </div>
    </div>
  );
}

import { useStore } from "./store";

export default function ServerPanel() {
  const selectedId = useStore((s) => s.selectedId);
  const server = useStore((s) => s.server);
  const clientCount = useStore((s) => Object.keys(s.clients).length);
  const select = useStore((s) => s.select);

  if (selectedId !== "server" || !server) return null;

  return (
    <div className="glass p-4 w-[300px] text-sm">
      <div className="flex items-start justify-between mb-3">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-slate-400">
            Server
          </div>
          <div className="font-mono text-base">{server.name}</div>
          <div className="text-xs text-slate-400">
            {server.lat.toFixed(2)}, {server.lon.toFixed(2)}
          </div>
        </div>
        <button
          onClick={() => select(null)}
          className="text-slate-400 hover:text-slate-100 text-lg leading-none"
          aria-label="close"
        >
          ×
        </button>
      </div>

      <div className="text-xs text-slate-400">
        {clientCount} clients
      </div>
    </div>
  );
}

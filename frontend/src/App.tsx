import { useEffect, useState } from "react";
import WorldMap from "./WorldMap";
import GlobalPanel from "./GlobalPanel";
import ClientPanel from "./ClientPanel";
import ServerPanel from "./ServerPanel";
import RunSelector from "./RunSelector";
import { useStore } from "./store";
import { loadTopology } from "./topology";
import { useRoundPolling } from "./rounds";
import { useRoundAnimator } from "./animator";

export default function App() {
  const [ready, setReady] = useState(false);
  useRoundPolling();
  useRoundAnimator();

  useEffect(() => {
    loadTopology().then(({ server, clients }) => {
      useStore.setState({ server, clients });
      setReady(true);
    });
  }, []);

  if (!ready) {
    return (
      <div className="flex h-full w-full items-center justify-center text-slate-400">
        Loading federation…
      </div>
    );
  }

  return (
    <div className="relative h-full w-full overflow-hidden">
      <WorldMap />

      <header className="absolute top-4 left-1/2 -translate-x-1/2 text-center pointer-events-none">
        <div className="text-xs uppercase tracking-[0.3em] text-slate-400">
          Federated Learning
        </div>
        <div className="text-lg font-semibold">Live training topology</div>
      </header>

      <div className="absolute top-4 left-4">
        <GlobalPanel />
      </div>

      <div className="absolute top-4 right-4">
        <ClientPanel />
        <ServerPanel />
      </div>

      <div className="absolute bottom-4 right-4">
        <RunSelector />
      </div>
    </div>
  );
}

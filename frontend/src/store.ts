import { create } from "zustand";

export type Client = {
  id: string;
  city: string;
  lat: number;
  lon: number;
  hardware: string | null;
  samples: number | null;
  local_acc: number | null;
  last_round_ms: number | null;
};

export type Server = { id: string; name: string; lat: number; lon: number };

export type RoundRow = {
  round_id: number;
  entity_id: string;
  download_ms: number;
  upload_ms: number;
  compute_ms: number;
  accuracy: number;
  loss: number;
  samples: number;
  model_bytes: number;
};

export type ClientAnim = {
  clientId: string;
  downloadMs: number;
  computeMs: number;
  uploadMs: number;
  accuracy: number;
  samples: number;
};

export type ActiveRound = {
  roundId: number;
  startedAt: number;          // performance.now() at start
  participants: ClientAnim[];
  totalMs: number;            // max(down+compute+up) across participants
};

type State = {
  server: Server | null;
  clients: Record<string, Client>;
  modelBytes: number;
  history: { round: number; accuracy: number; loss: number }[];
  selectedId: string | null;
  selectedRun: string;
  // animation state
  roundsData: Map<number, ClientAnim[]>;   // only rounds where server has finished aggregating
  activeRound: ActiveRound | null;
  lastAnimatedRound: number;

  select: (id: string | null) => void;
  setSelectedRun: (run: string) => void;
  applyRounds: (rows: RoundRow[]) => void;
  advanceRound: () => void;
};

export const useStore = create<State>((set, get) => ({
  server: null,
  clients: {},
  modelBytes: 0,
  history: [],
  selectedId: null,
  selectedRun: "live",
  roundsData: new Map(),
  activeRound: null,
  lastAnimatedRound: 0,

  select: (id) => set({ selectedId: id }),

  setSelectedRun: (run) => {
    // Switching runs invalidates everything the animator was about to play.
    const clients = { ...get().clients };
    for (const id of Object.keys(clients)) {
      clients[id] = { ...clients[id], local_acc: null, last_round_ms: null, samples: null };
    }
    set({
      selectedRun: run,
      history: [],
      roundsData: new Map(),
      activeRound: null,
      lastAnimatedRound: 0,
      clients,
    });
  },

  applyRounds: (rows) => {
    const serverByRound = new Map<number, RoundRow>();
    const clientsByRound = new Map<number, ClientAnim[]>();
    const serverRounds = new Set<number>();
    let modelBytes = 0;

    for (const r of rows) {
      if (r.entity_id === "server") {
        serverByRound.set(r.round_id, r);
        serverRounds.add(r.round_id);
      } else {
        if (!clientsByRound.has(r.round_id)) clientsByRound.set(r.round_id, []);
        clientsByRound.get(r.round_id)!.push({
          clientId: r.entity_id,
          downloadMs: r.download_ms,
          computeMs: r.compute_ms,
          uploadMs: r.upload_ms,
          accuracy: r.accuracy,
          samples: r.samples,
        });
        if (r.model_bytes && !modelBytes) modelBytes = r.model_bytes;
      }
    }

    const history = [...serverByRound.entries()]
      .sort(([a], [b]) => a - b)
      .map(([round, r]) => ({ round, accuracy: r.accuracy, loss: r.loss }));

    // a round is animatable once the server has written its row (aggregation done)
    const roundsData = new Map<number, ClientAnim[]>();
    for (const rid of serverRounds) {
      const parts = clientsByRound.get(rid);
      if (parts && parts.length) roundsData.set(rid, parts);
    }

    set({ history, roundsData, modelBytes });
  },

  advanceRound: () => {
    const s = get();
    if (s.activeRound) {
      const elapsed = performance.now() - s.activeRound.startedAt;
      if (elapsed >= s.activeRound.totalMs) {
        // commit this round's per-client data onto the participating clients
        const clients = { ...s.clients };
        for (const c of s.activeRound.participants) {
          const existing = clients[c.clientId];
          if (!existing) continue;
          clients[c.clientId] = {
            ...existing,
            local_acc: c.accuracy,
            last_round_ms: Math.round(c.downloadMs + c.computeMs + c.uploadMs),
            samples: c.samples,
          };
        }
        set({
          activeRound: null,
          lastAnimatedRound: s.activeRound.roundId,
          clients,
        });
      }
      return;
    }
    let next = Infinity;
    for (const rid of s.roundsData.keys()) {
      if (rid > s.lastAnimatedRound && rid < next) next = rid;
    }
    if (!isFinite(next)) return;
    const participants = s.roundsData.get(next)!;
    const totalMs = Math.max(
      ...participants.map((c) => c.downloadMs + c.computeMs + c.uploadMs),
    );
    set({
      activeRound: { roundId: next, startedAt: performance.now(), participants, totalMs },
    });
  },
}));

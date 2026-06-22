import type { Client, Server } from "./store";

export type Topology = { server: Server; clients: Record<string, Client> };

export async function loadTopology(): Promise<Topology> {
  const res = await fetch("/api/topology");
  if (!res.ok) throw new Error(`topology fetch failed: ${res.status}`);
  return res.json();
}

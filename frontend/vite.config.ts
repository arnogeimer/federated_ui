import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { parse as parseToml } from "smol-toml";
import { existsSync, readFileSync, readdirSync } from "fs";
import { resolve } from "path";
import { spawnSync } from "child_process";

const ROOT = resolve(__dirname, "..");
const DB_PATH = resolve(ROOT, "fl.db");
const RUNS_DIR = resolve(ROOT, "runs");
const FED_TOML = resolve(ROOT, "federation.toml");
const CITY_CSV = resolve(ROOT, "out", "city_database.csv");

function listRuns(): string[] {
  const out: string[] = [];
  if (existsSync(DB_PATH)) out.push("live");
  if (existsSync(RUNS_DIR)) {
    for (const f of readdirSync(RUNS_DIR).sort()) {
      if (f.endsWith(".db")) out.push(f.replace(/\.db$/, ""));
    }
  }
  return out;
}

function dbPathFor(run: string): string {
  if (run === "live") return DB_PATH;
  // Strip path separators to keep the lookup inside RUNS_DIR.
  const safe = run.replace(/[/\\]/g, "");
  return resolve(RUNS_DIR, `${safe}.db`);
}

const PY_QUERY = `
import sqlite3, json, sys
try:
    conn = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    print(json.dumps([dict(r) for r in conn.execute(sys.argv[2])]))
except Exception:
    print("[]")
`;

function queryRounds(dbPath: string): unknown[] {
  if (!existsSync(dbPath)) return [];
  const r = spawnSync(
    "python3",
    ["-c", PY_QUERY, dbPath, "SELECT * FROM rounds ORDER BY round_id, entity_id"],
    { encoding: "utf8" },
  );
  if (r.status !== 0) return [];
  try {
    return JSON.parse(r.stdout);
  } catch {
    return [];
  }
}

function loadCityCoords(): Map<string, { lat: number; lon: number }> {
  const text = readFileSync(CITY_CSV, "utf8");
  const lines = text.trim().split("\n");
  const headers = lines[0].split(",");
  const cIdx = headers.indexOf("city");
  const latIdx = headers.indexOf("lat");
  const lonIdx = headers.indexOf("lon");
  const out = new Map<string, { lat: number; lon: number }>();
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",");
    out.set(cols[cIdx], { lat: parseFloat(cols[latIdx]), lon: parseFloat(cols[lonIdx]) });
  }
  return out;
}

function buildTopology() {
  const cfg = parseToml(readFileSync(FED_TOML, "utf8")) as Record<string, any>;
  const cities = loadCityCoords();
  const sc = cities.get(cfg.server.city);
  if (!sc) throw new Error(`server city not in CSV: ${cfg.server.city}`);
  const server = { id: "server", name: cfg.server.city, lat: sc.lat, lon: sc.lon };
  const clients: Record<string, any> = {};
  for (const key of Object.keys(cfg)) {
    if (!key.startsWith("client_")) continue;
    const entry = cfg[key];
    const c = cities.get(entry.city);
    if (!c) throw new Error(`client city not in CSV: ${entry.city} (${key})`);
    clients[key] = {
      id: key, city: entry.city, lat: c.lat, lon: c.lon,
      hardware: entry.hardware ?? null,
      samples: null,
      local_acc: null, last_round_ms: null,
    };
  }
  return { server, clients };
}

function flApi(): Plugin {
  return {
    name: "fl-api",
    configureServer(server) {
      server.middlewares.use("/api/topology", (_req, res) => {
        res.setHeader("Content-Type", "application/json");
        try {
          res.end(JSON.stringify(buildTopology()));
        } catch (e: any) {
          res.statusCode = 500;
          res.end(JSON.stringify({ error: String(e?.message ?? e) }));
        }
      });
      server.middlewares.use("/api/runs", (_req, res) => {
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify(listRuns()));
      });
      server.middlewares.use("/api/rounds", (req, res) => {
        const q = (req.url ?? "").split("?")[1] ?? "";
        const run = new URLSearchParams(q).get("run") ?? "live";
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify(queryRounds(dbPathFor(run))));
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), flApi()],
  server: {
    host: "127.0.0.1",
    port: 5173,
  },
});

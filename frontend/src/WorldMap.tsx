import { useEffect, useMemo, useState } from "react";
import {
  ComposableMap,
  Geographies,
  Geography,
  Marker,
  Line,
  ZoomableGroup,
} from "react-simple-maps";
import { geoInterpolate } from "d3-geo";
import { useStore, type ClientAnim } from "./store";

const GEO_URL =
  "https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json";

type Phase = "download" | "compute" | "upload" | "done";

function useAnimationFrame() {
  const [, setTick] = useState(0);
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      setTick((t) => (t + 1) & 0xffff);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
}

function phaseAt(elapsed: number, c: ClientAnim): { phase: Phase; progress: number } {
  if (elapsed < c.downloadMs) return { phase: "download", progress: elapsed / c.downloadMs };
  const afterDl = elapsed - c.downloadMs;
  if (afterDl < c.computeMs) return { phase: "compute", progress: afterDl / c.computeMs };
  const afterCompute = afterDl - c.computeMs;
  if (afterCompute < c.uploadMs)
    return { phase: "upload", progress: afterCompute / c.uploadMs };
  return { phase: "done", progress: 1 };
}

export default function WorldMap() {
  useAnimationFrame();

  const server = useStore((s) => s.server);
  const clients = useStore((s) => s.clients);
  const selectedId = useStore((s) => s.selectedId);
  const select = useStore((s) => s.select);
  const activeRound = useStore((s) => s.activeRound);

  const clientList = useMemo(() => Object.values(clients), [clients]);

  // recomputed every animation frame (useAnimationFrame above forces re-render)
  const inFlight = new Map<string, { phase: Phase; progress: number }>();
  if (activeRound) {
    const elapsed = performance.now() - activeRound.startedAt;
    for (const c of activeRound.participants) inFlight.set(c.clientId, phaseAt(elapsed, c));
  }

  return (
    <ComposableMap
      projection="geoEqualEarth"
      projectionConfig={{ scale: 175 }}
      style={{ width: "100%", height: "100%", background: "#ffffff" }}
    >
      <ZoomableGroup center={[10, 20]} zoom={1} minZoom={0.8} maxZoom={6}>
        <Geographies geography={GEO_URL}>
          {({ geographies }) =>
            geographies.map((geo) => (
              <Geography
                key={geo.rsmKey}
                geography={geo}
                style={{
                  default: { fill: "#0f1e36", stroke: "#1f3658", strokeWidth: 0.4, outline: "none" },
                  hover: { fill: "#142849", outline: "none" },
                  pressed: { fill: "#0f1e36", outline: "none" },
                }}
              />
            ))
          }
        </Geographies>

        {/* growing arcs during download / upload */}
        {server &&
          [...inFlight.entries()].flatMap(([cid, p]) => {
            const c = clients[cid];
            if (!c || (p.phase !== "download" && p.phase !== "upload")) return [];
            const srv: [number, number] = [server.lon, server.lat];
            const cli: [number, number] = [c.lon, c.lat];
            const [from, to] = p.phase === "download" ? [srv, cli] : [cli, srv];
            const partial = geoInterpolate(from, to)(p.progress) as [number, number];
            const color = "#3affd1";
            return [
              <Line
                key={`${cid}-${p.phase}`}
                from={from}
                to={partial}
                stroke={color}
                strokeWidth={1.2}
                strokeLinecap="round"
                style={{ filter: `drop-shadow(0 0 3px ${color}aa)` }}
              />,
            ];
          })}

        {clientList.map((c) => {
          const selected = selectedId === c.id;
          const p = inFlight.get(c.id);
          const computing = p?.phase === "compute";
          return (
            <Marker
              key={c.id}
              coordinates={[c.lon, c.lat]}
              onClick={() => select(c.id)}
              style={{ default: { cursor: "pointer" } } as any}
            >
              {selected && (
                <circle r={9} fill="none" stroke="#cfe0ff" strokeWidth={0.8} opacity={0.45} />
              )}
              {computing && (
                <g transform="translate(-9, 9)">
                  <rect width={18} height={2.5} rx={0.8} fill="#1a2440" />
                  <rect
                    width={18 * (p?.progress ?? 0)}
                    height={2.5}
                    rx={0.8}
                    fill="#ffa53d"
                    style={{ filter: "drop-shadow(0 0 2px #ffa53d88)" }}
                  />
                </g>
              )}
              <circle
                r={selected ? 7 : 5}
                fill="#d8e3f5"
                stroke="#0b1224"
                strokeWidth={0.6}
              >
                <title>
                  {c.id} — {c.city}
                  {p ? ` (${p.phase})` : ""}
                </title>
              </circle>
            </Marker>
          );
        })}

        {server && (
          <Marker
            coordinates={[server.lon, server.lat]}
            onClick={() => select("server")}
            style={{ default: { cursor: "pointer" } } as any}
          >
            <circle r={5} fill="#ff3b3b" stroke="#1a0306" strokeWidth={0.8}>
              <title>{server.name}</title>
            </circle>
            <circle
              r={9}
              fill="none"
              stroke="#ff3b3b"
              strokeWidth={0.8}
              opacity={0.5}
              className="fl-pulse"
            />
          </Marker>
        )}
      </ZoomableGroup>
    </ComposableMap>
  );
}

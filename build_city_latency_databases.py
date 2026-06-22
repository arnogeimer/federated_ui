#!/usr/bin/env python3
"""
build_city_latency_databases.py

Build two databases for a global city network simulation:

1. City database:
   - Major/capital city list
   - Ookla fixed/mobile performance aggregated to each city
   - Local access latency/speed information

2. Ping mesh database:
   - RIPE Atlas anchor mesh ping measurements
   - Source/destination anchors mapped to nearest city
   - City-pair RTT mesh
   - Ookla city attributes joined on both endpoints

The script is intentionally conservative:
- Drops failed pings, e.g. avg == -1 or rcvd == 0
- Maps probes/anchors to cities only if they are within MAX_CITY_DISTANCE_KM
- Aggregates city-pair pings using medians to reduce outlier impact

Example:
    uv add pandas geopandas shapely pyproj requests pyarrow tqdm

    uv run python build_city_latency_databases.py \
        --year 2024 \
        --quarter 4 \
        --network fixed \
        --city-radius-km 25 \
        --max-city-distance-km 50 \
        --output-dir ./out

Outputs:
    out/city_database.parquet
    out/city_database.csv
    out/ping_mesh_database.parquet
    out/ping_mesh_database.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests
from pyproj import Geod
from tqdm import tqdm

try:
    import geopandas as gpd
except ImportError as exc:
    raise SystemExit(
        "Missing geopandas. Install dependencies with:\n"
        "  uv add pandas geopandas shapely pyproj requests pyarrow tqdm"
    ) from exc


NATURAL_EARTH_POPULATED_PLACES_URL = (
    "https://naturalearth.s3.amazonaws.com/10m_cultural/"
    "ne_10m_populated_places.zip"
)

RIPE_ANCHOR_MEASUREMENTS_URL = "https://atlas.ripe.net/api/v2/anchor-measurements/"
RIPE_ANCHORS_URL = "https://atlas.ripe.net/api/v2/anchors/"
RIPE_PROBES_URL = "https://atlas.ripe.net/api/v2/probes/"

GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class Config:
    year: int
    quarter: int
    network: str
    city_radius_km: float
    max_city_distance_km: float
    min_city_tests: int
    max_rtt_ms: float
    output_dir: Path
    sleep_s: float
    limit_measurements: int | None
    use_cached_ripe: bool


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, flush=True)


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json_paginated(url: str, sleep_s: float = 0.0) -> list[dict[str, Any]]:
    """Read a paginated RIPE Atlas-style endpoint with results/next keys."""
    rows: list[dict[str, Any]] = []
    next_url: str | None = url

    while next_url:
        r = requests.get(next_url, timeout=60)
        r.raise_for_status()
        payload = r.json()
        rows.extend(payload.get("results", []))
        next_url = payload.get("next")
        if sleep_s:
            time.sleep(sleep_s)

    return rows


def weighted_avg(group: pd.DataFrame, value_col: str, weight_col: str = "tests") -> float:
    values = group[value_col]
    weights = group[weight_col]
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))


def geodesic_km(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    _, _, distance_m = GEOD.inv(lon_a, lat_a, lon_b, lat_b)
    return float(distance_m / 1000.0)


def normalize_city_id(city: pd.Series, country: pd.Series) -> pd.Series:
    return (
        city.astype(str).str.lower().str.strip().str.replace(r"\s+", "_", regex=True)
        + "__"
        + country.astype(str).str.lower().str.strip().str.replace(r"\s+", "_", regex=True)
    )


# -----------------------------------------------------------------------------
# Ookla + Natural Earth city database
# -----------------------------------------------------------------------------


def ookla_parquet_url(year: int, quarter: int, network: str) -> str:
    """
    Build Ookla Open Data parquet URL.

    The month in the file name is the first month of the quarter:
      Q1 -> 01, Q2 -> 04, Q3 -> 07, Q4 -> 10
    """
    if network not in {"fixed", "mobile"}:
        raise ValueError("network must be 'fixed' or 'mobile'")
    if quarter not in {1, 2, 3, 4}:
        raise ValueError("quarter must be 1, 2, 3, or 4")

    month = {1: "01", 2: "04", 3: "07", 4: "10"}[quarter]
    return (
        "https://ookla-open-data.s3.amazonaws.com/"
        f"parquet/performance/type={network}/year={year}/quarter={quarter}/"
        f"{year}-{month}-01_performance_{network}_tiles.parquet"
    )


def load_ookla_tiles(year: int, quarter: int, network: str) -> gpd.GeoDataFrame:
    url = ookla_parquet_url(year, quarter, network)
    log(f"Loading Ookla {network} tiles from: {url}")
    df = pd.read_parquet(url)

    required = {"tile_x", "tile_y", "avg_d_kbps", "avg_u_kbps", "tests", "devices"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Ookla parquet is missing required columns: {sorted(missing)}")

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["tile_x"], df["tile_y"]),
        crs="EPSG:4326",
    )
    return gdf


def load_major_cities(min_population: int = 500_000) -> gpd.GeoDataFrame:
    log("Loading Natural Earth populated places...")
    cities = gpd.read_file(NATURAL_EARTH_POPULATED_PLACES_URL)

    # Natural Earth columns normally include NAME, ADM0NAME, POP_MAX, ADM0CAP.
    required = {"NAME", "ADM0NAME", "POP_MAX", "ADM0CAP", "geometry"}
    missing = required - set(cities.columns)
    if missing:
        raise ValueError(f"Natural Earth data is missing required columns: {sorted(missing)}")

    major = cities[
        (cities["POP_MAX"].fillna(0) >= min_population)
        | (cities["ADM0CAP"].astype(str) == "1")
    ].copy()

    major = major.rename(
        columns={
            "NAME": "city",
            "ADM0NAME": "country",
            "POP_MAX": "population",
            "ADM0CAP": "is_admin0_capital_raw",
        }
    )

    major["is_capital"] = major["is_admin0_capital_raw"].astype(str).eq("1")
    major["lon"] = major.geometry.x
    major["lat"] = major.geometry.y
    major["city_id"] = normalize_city_id(major["city"], major["country"])

    keep = [
        "city_id",
        "city",
        "country",
        "population",
        "is_capital",
        "lat",
        "lon",
        "geometry",
    ]
    major = major[keep].drop_duplicates(subset=["city_id"]).reset_index(drop=True)
    log(f"Loaded {len(major):,} major/capital cities.")
    return major


def build_city_database(
    ookla: gpd.GeoDataFrame,
    cities: gpd.GeoDataFrame,
    city_radius_km: float,
    min_city_tests: int,
) -> gpd.GeoDataFrame:
    """Aggregate Ookla tile metrics to major/capital cities."""
    log(f"Joining Ookla tiles to cities within {city_radius_km:g} km...")

    ookla_m = ookla.to_crs("EPSG:3857")
    cities_m = cities.to_crs("EPSG:3857")

    matched = gpd.sjoin_nearest(
        ookla_m,
        cities_m[["city_id", "city", "country", "population", "is_capital", "lat", "lon", "geometry"]],
        how="inner",
        max_distance=city_radius_km * 1000.0,
        distance_col="distance_to_city_m",
    )

    log(f"Matched {len(matched):,} Ookla tiles to cities.")

    def summarize_city(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "tiles": int(len(group)),
                "tests": int(group["tests"].sum()),
                "devices": int(group["devices"].sum()),
                "avg_download_kbps": weighted_avg(group, "avg_d_kbps"),
                "avg_upload_kbps": weighted_avg(group, "avg_u_kbps"),
                "avg_latency_down_ms": weighted_avg(group, "avg_lat_down_ms")
                if "avg_lat_down_ms" in group.columns
                else np.nan,
                "avg_latency_up_ms": weighted_avg(group, "avg_lat_up_ms")
                if "avg_lat_up_ms" in group.columns
                else np.nan,
                "median_distance_to_city_m": float(group["distance_to_city_m"].median()),
            }
        )

    city_stats = (
        matched.groupby(
            ["city_id", "city", "country", "population", "is_capital", "lat", "lon"],
            as_index=False,
        )
        .apply(summarize_city)
        .reset_index(drop=True)
    )

    city_stats["avg_download_mbps"] = city_stats["avg_download_kbps"] / 1000.0
    city_stats["avg_upload_mbps"] = city_stats["avg_upload_kbps"] / 1000.0

    city_stats = city_stats[city_stats["tests"] >= min_city_tests].copy()
    city_stats = city_stats.sort_values(["tests", "population"], ascending=False)

    city_db = gpd.GeoDataFrame(
        city_stats,
        geometry=gpd.points_from_xy(city_stats["lon"], city_stats["lat"]),
        crs="EPSG:4326",
    )

    log(f"Built city database with {len(city_db):,} cities after min-tests filter.")
    return city_db


# -----------------------------------------------------------------------------
# RIPE Atlas anchor/probe metadata
# -----------------------------------------------------------------------------


def load_or_fetch_anchors(output_dir: Path, sleep_s: float, use_cache: bool) -> pd.DataFrame:
    cache = output_dir / "ripe_anchors_raw.parquet"
    if use_cache and cache.exists():
        log(f"Loading cached RIPE anchors: {cache}")
        return pd.read_parquet(cache)

    log("Fetching RIPE Atlas anchors...")
    raw = read_json_paginated(RIPE_ANCHORS_URL, sleep_s=sleep_s)

    rows: list[dict[str, Any]] = []
    for a in raw:
        coords = (a.get("geometry") or {}).get("coordinates") or [None, None]
        rows.append(
            {
                "anchor_id": a.get("id"),
                "target_prb_id": a.get("probe"),
                "anchor_fqdn": a.get("fqdn"),
                "anchor_city_ripe": a.get("city"),
                "anchor_country_code": a.get("country"),
                "anchor_lon": coords[0] if len(coords) > 0 else None,
                "anchor_lat": coords[1] if len(coords) > 1 else None,
                # API field names have varied; keep multiple likely possibilities.
                "target_ipv4": a.get("ip_v4") or a.get("ipv4") or a.get("address_v4"),
                "target_ipv6": a.get("ip_v6") or a.get("ipv6") or a.get("address_v6"),
                "raw": a,
            }
        )

    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    log(f"Fetched {len(df):,} RIPE anchors.")
    return df


def fetch_probe_metadata(prb_ids: Iterable[int], output_dir: Path, sleep_s: float, use_cache: bool) -> pd.DataFrame:
    """
    Fetch RIPE probe metadata for source probes.

    Anchor metadata sometimes covers target probes, but measurement results contain source prb_id.
    This function maps prb_id -> lat/lon/country/asn/is_anchor.
    """
    cache = output_dir / "ripe_probe_metadata.parquet"
    prb_ids = sorted({int(x) for x in prb_ids if pd.notna(x)})

    if use_cache and cache.exists():
        cached = pd.read_parquet(cache)
        have = set(cached["prb_id"].astype(int)) if "prb_id" in cached.columns else set()
        missing = [x for x in prb_ids if x not in have]
        if not missing:
            log(f"Loading cached RIPE probe metadata: {cache}")
            return cached[cached["prb_id"].isin(prb_ids)].copy()
        log(f"Cache has {len(have):,} probes; fetching {len(missing):,} missing probes...")
        rows = cached.to_dict("records")
        ids_to_fetch = missing
    else:
        rows = []
        ids_to_fetch = prb_ids

    for prb_id in tqdm(ids_to_fetch, desc="Fetching RIPE probes"):
        try:
            r = requests.get(f"{RIPE_PROBES_URL}{prb_id}/", timeout=30)
            r.raise_for_status()
            p = r.json()
            coords = (p.get("geometry") or {}).get("coordinates") or [None, None]
            rows.append(
                {
                    "prb_id": prb_id,
                    "probe_lon": coords[0] if len(coords) > 0 else None,
                    "probe_lat": coords[1] if len(coords) > 1 else None,
                    "probe_country_code": p.get("country_code"),
                    "probe_asn_v4": p.get("asn_v4"),
                    "probe_asn_v6": p.get("asn_v6"),
                    "probe_status": (p.get("status") or {}).get("name"),
                    "probe_is_anchor": p.get("is_anchor"),
                    "probe_address_v4": p.get("address_v4"),
                    "probe_address_v6": p.get("address_v6"),
                }
            )
            if sleep_s:
                time.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            log(f"Warning: failed to fetch probe {prb_id}: {exc}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["prb_id"])
    df.to_parquet(cache, index=False)
    return df[df["prb_id"].isin(prb_ids)].copy()


def map_points_to_nearest_city(
    points: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    cities: gpd.GeoDataFrame,
    max_distance_km: float,
    prefix: str,
) -> pd.DataFrame:
    """Map arbitrary lon/lat points to nearest city within threshold."""
    valid = points.dropna(subset=[lon_col, lat_col]).copy()
    if valid.empty:
        return pd.DataFrame()

    point_gdf = gpd.GeoDataFrame(
        valid,
        geometry=gpd.points_from_xy(valid[lon_col], valid[lat_col]),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin_nearest(
        point_gdf.to_crs("EPSG:3857"),
        cities.to_crs("EPSG:3857")[
            ["city_id", "city", "country", "lat", "lon", "geometry"]
        ],
        how="left",
        distance_col=f"{prefix}_distance_to_city_m",
    )

    joined = joined[joined[f"{prefix}_distance_to_city_m"] <= max_distance_km * 1000.0].copy()
    joined = joined.drop(columns=["geometry", "index_right"], errors="ignore")

    joined = joined.rename(
        columns={
            "city_id": f"{prefix}_city_id",
            "city": f"{prefix}_city",
            "country": f"{prefix}_country",
            "lat": f"{prefix}_city_lat",
            "lon": f"{prefix}_city_lon",
        }
    )
    return pd.DataFrame(joined)


# -----------------------------------------------------------------------------
# RIPE Atlas measurements and ping mesh
# -----------------------------------------------------------------------------


def load_anchor_measurements(output_dir: Path, sleep_s: float, use_cache: bool) -> pd.DataFrame:
    cache = output_dir / "ripe_anchor_measurements.parquet"
    if use_cache and cache.exists():
        log(f"Loading cached RIPE anchor measurements: {cache}")
        return pd.read_parquet(cache)

    log("Fetching RIPE Atlas anchor-measurements index...")
    raw = read_json_paginated(RIPE_ANCHOR_MEASUREMENTS_URL, sleep_s=sleep_s)
    rows = []
    for item in raw:
        rows.append(
            {
                "id": item.get("id"),
                "type": item.get("type"),
                "is_mesh": item.get("is_mesh"),
                "measurement": item.get("measurement"),
                "target": item.get("target"),
                "anchor": item.get("anchor"),
                "description": item.get("description"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    log(f"Fetched {len(df):,} anchor-measurement records.")
    return df


def fetch_latest_measurement_results(measurement_url: str) -> list[dict[str, Any]]:
    latest_url = measurement_url.rstrip("/") + "/latest/"
    r = requests.get(latest_url, timeout=90)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "results" in payload:
        return payload["results"]
    return []


def load_or_fetch_latest_ping_results(
    measurements: pd.DataFrame,
    output_dir: Path,
    sleep_s: float,
    limit_measurements: int | None,
    use_cache: bool,
) -> pd.DataFrame:
    cache = output_dir / "ripe_latest_ping_results.parquet"
    if use_cache and cache.exists():
        log(f"Loading cached latest ping results: {cache}")
        return pd.read_parquet(cache)

    mesh_pings = measurements[
        (measurements["type"] == "ping") & (measurements["is_mesh"] == True)  # noqa: E712
    ].copy()

    if limit_measurements is not None:
        mesh_pings = mesh_pings.head(limit_measurements).copy()
        log(f"Limiting to first {limit_measurements:,} mesh ping measurements.")

    log(f"Fetching latest results for {len(mesh_pings):,} RIPE mesh ping measurements...")

    rows: list[dict[str, Any]] = []
    for _, msm in tqdm(mesh_pings.iterrows(), total=len(mesh_pings), desc="Fetching latest pings"):
        measurement_url = msm.get("measurement")
        if not isinstance(measurement_url, str) or not measurement_url:
            continue

        try:
            results = fetch_latest_measurement_results(measurement_url)
            for row in results:
                row = dict(row)
                row["measurement_url"] = measurement_url
                row["anchor_measurement_id"] = msm.get("id")
                rows.append(row)
            if sleep_s:
                time.sleep(sleep_s)
        except Exception as exc:  # noqa: BLE001
            log(f"Warning: failed latest results for {measurement_url}: {exc}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache, index=False)
    log(f"Fetched {len(df):,} latest ping result rows.")
    return df


def build_anchor_ip_lookup(
    anchors: pd.DataFrame,
    cities: gpd.GeoDataFrame,
    max_city_distance_km: float,
) -> pd.DataFrame:
    """Map RIPE anchors and their IPs to nearest city."""
    anchor_city = map_points_to_nearest_city(
        anchors,
        lon_col="anchor_lon",
        lat_col="anchor_lat",
        cities=cities,
        max_distance_km=max_city_distance_km,
        prefix="target",
    )

    if anchor_city.empty:
        return pd.DataFrame()

    lookup_rows = []
    for _, row in anchor_city.iterrows():
        for ip_col in ["target_ipv4", "target_ipv6"]:
            ip = row.get(ip_col)
            if isinstance(ip, str) and ip.strip():
                record = row.to_dict()
                record["dst_addr"] = ip.strip()
                record["dst_ip_version"] = "v4" if ip_col == "target_ipv4" else "v6"
                lookup_rows.append(record)

    lookup = pd.DataFrame(lookup_rows)
    lookup = lookup.drop_duplicates(subset=["dst_addr"])
    log(f"Built anchor IP lookup with {len(lookup):,} IPs mapped to cities.")
    return lookup


def build_ping_mesh_database(
    latest_pings: pd.DataFrame,
    anchors: pd.DataFrame,
    cities: gpd.GeoDataFrame,
    city_db: gpd.GeoDataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """
    Aggregate RIPE Atlas ping results to a city-pair mesh.

    Output columns:
        source_city_id, source_city, source_country,
        target_city_id, target_city, target_country,
        latency_ms     -- median network RTT
        handshake_ms   -- 2 * latency_ms (TCP + TLS 1.3 ~ 2 RTTs)

    Packet loss is intentionally not modelled here: the RIPE probe fleet has
    too many offline/unreachable probes for sent/rcvd ratios to reflect real
    network loss. Model loss probabilistically downstream instead.
    """
    if latest_pings.empty:
        log("No RIPE ping results available; returning empty ping mesh database.")
        return pd.DataFrame()

    log("Cleaning RIPE ping results...")
    pings = latest_pings.copy()

    for col in ["avg", "min", "max", "rcvd", "sent", "prb_id", "timestamp"]:
        if col in pings.columns:
            pings[col] = pd.to_numeric(pings[col], errors="coerce")

    required = {"prb_id", "dst_addr", "avg", "rcvd", "sent"}
    missing = required - set(pings.columns)
    if missing:
        raise ValueError(f"RIPE latest ping results missing required columns: {sorted(missing)}")

    # Keep all ping-type rows with usable prb_id/dst_addr/sent — including failed
    # attempts (rcvd == 0). We need them for the loss calculation.
    pings = pings[pings.get("type", "ping") == "ping"].copy()
    pings = pings.dropna(subset=["prb_id", "dst_addr", "sent"])
    pings = pings[pings["sent"] > 0]
    log(f"Kept {len(pings):,} ping rows (incl. failed attempts) for city mapping.")

    # Source probe -> nearest source city.
    probe_meta = fetch_probe_metadata(
        pings["prb_id"].astype(int).unique(),
        output_dir=cfg.output_dir,
        sleep_s=cfg.sleep_s,
        use_cache=cfg.use_cached_ripe,
    )

    source_probe_city = map_points_to_nearest_city(
        probe_meta,
        lon_col="probe_lon",
        lat_col="probe_lat",
        cities=cities,
        max_distance_km=cfg.max_city_distance_km,
        prefix="source",
    )

    source_cols = [c for c in ["prb_id", "source_city_id", "source_city", "source_country"]
                   if c in source_probe_city.columns]
    pings = pings.merge(source_probe_city[source_cols], on="prb_id", how="left")
    pings = pings.dropna(subset=["source_city_id"])

    # Destination IP -> RIPE anchor -> nearest target city.
    anchor_ip_lookup = build_anchor_ip_lookup(
        anchors=anchors,
        cities=cities,
        max_city_distance_km=cfg.max_city_distance_km,
    )

    if anchor_ip_lookup.empty:
        log("No anchor IPs mapped to cities; returning empty ping mesh database.")
        return pd.DataFrame()

    target_cols = [c for c in ["dst_addr", "target_city_id", "target_city", "target_country"]
                   if c in anchor_ip_lookup.columns]
    pings = pings.merge(anchor_ip_lookup[target_cols], on="dst_addr", how="left")
    pings = pings.dropna(subset=["target_city_id"])
    pings = pings[pings["source_city_id"] != pings["target_city_id"]].copy()
    log(f"Rows with source+target city mapping: {len(pings):,}")

    if pings.empty:
        return pd.DataFrame()

    group_cols = [
        "source_city_id", "source_city", "source_country",
        "target_city_id", "target_city", "target_country",
    ]

    # RTT is computed only from successful, in-range samples.
    valid = pings[
        (pings["rcvd"] > 0) & (pings["avg"] >= 0) & (pings["avg"] <= cfg.max_rtt_ms)
    ]
    mesh = (
        valid.groupby(group_cols, as_index=False)
        .agg(latency_ms=("avg", "median"))
    )
    mesh["handshake_ms"] = 2.0 * mesh["latency_ms"]

    mesh = mesh[group_cols + ["latency_ms", "handshake_ms"]]
    mesh = mesh.sort_values(["source_city_id", "target_city_id"]).reset_index(drop=True)
    log(f"Built ping mesh database with {len(mesh):,} city pairs.")
    return mesh


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(description="Build Ookla city DB + RIPE Atlas city-pair ping mesh.")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--quarter", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--network", type=str, default="fixed", choices=["fixed", "mobile"])
    parser.add_argument(
        "--city-radius-km",
        type=float,
        default=25.0,
        help="Radius around each city point used to aggregate Ookla tiles.",
    )
    parser.add_argument(
        "--max-city-distance-km",
        type=float,
        default=50.0,
        help="Max distance for assigning RIPE probes/anchors to nearest city.",
    )
    parser.add_argument(
        "--min-city-tests",
        type=int,
        default=100,
        help="Drop cities with fewer Ookla tests than this.",
    )
    parser.add_argument(
        "--max-rtt-ms",
        type=float,
        default=2000.0,
        help="Drop RIPE ping rows above this RTT as likely unusable/outlier data.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./out"))
    parser.add_argument(
        "--sleep-s",
        type=float,
        default=0.05,
        help="Small delay between RIPE API calls.",
    )
    parser.add_argument(
        "--limit-measurements",
        type=int,
        default=None,
        help="Debug option: only fetch this many RIPE mesh ping measurements.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached RIPE API parquet files and refetch.",
    )

    args = parser.parse_args(argv)
    return Config(
        year=args.year,
        quarter=args.quarter,
        network=args.network,
        city_radius_km=args.city_radius_km,
        max_city_distance_km=args.max_city_distance_km,
        min_city_tests=args.min_city_tests,
        max_rtt_ms=args.max_rtt_ms,
        output_dir=args.output_dir,
        sleep_s=args.sleep_s,
        limit_measurements=args.limit_measurements,
        use_cached_ripe=not args.no_cache,
    )


def main(argv: list[str]) -> int:
    cfg = parse_args(argv)
    ensure_output_dir(cfg.output_dir)

    # 1. City database from Natural Earth + Ookla.
    cities = load_major_cities(min_population=500_000)
    ookla = load_ookla_tiles(cfg.year, cfg.quarter, cfg.network)
    city_db = build_city_database(
        ookla=ookla,
        cities=cities,
        city_radius_km=cfg.city_radius_km,
        min_city_tests=cfg.min_city_tests,
    )

    # 2. RIPE Atlas city-pair ping mesh.
    anchors = load_or_fetch_anchors(cfg.output_dir, sleep_s=cfg.sleep_s, use_cache=cfg.use_cached_ripe)
    measurements = load_anchor_measurements(cfg.output_dir, sleep_s=cfg.sleep_s, use_cache=cfg.use_cached_ripe)
    latest_pings = load_or_fetch_latest_ping_results(
        measurements=measurements,
        output_dir=cfg.output_dir,
        sleep_s=cfg.sleep_s,
        limit_measurements=cfg.limit_measurements,
        use_cache=cfg.use_cached_ripe,
    )

    ping_mesh = build_ping_mesh_database(
        latest_pings=latest_pings,
        anchors=anchors,
        cities=cities,
        city_db=city_db,
        cfg=cfg,
    )

    ping_parquet = cfg.output_dir / "ping_mesh_database.parquet"
    ping_csv = cfg.output_dir / "ping_mesh_database.csv"
    ping_mesh.to_parquet(ping_parquet, index=False)
    ping_mesh.to_csv(ping_csv, index=False)
    log(f"Saved ping mesh database:\n  {ping_parquet}\n  {ping_csv}")

    # 3. Slim city database to only cities that appear in the mesh.
    mesh_city_ids = set(ping_mesh.get("source_city_id", pd.Series(dtype=str))) | set(
        ping_mesh.get("target_city_id", pd.Series(dtype=str))
    )
    city_slim_cols = ["city_id", "city", "country", "lat", "lon",
                      "avg_download_mbps", "avg_upload_mbps"]
    city_slim = (
        pd.DataFrame(city_db.drop(columns="geometry", errors="ignore"))
        [city_slim_cols]
    )
    if mesh_city_ids:
        city_slim = city_slim[city_slim["city_id"].isin(mesh_city_ids)].copy()
    city_slim = city_slim.sort_values("city_id").reset_index(drop=True)

    city_parquet = cfg.output_dir / "city_database.parquet"
    city_csv = cfg.output_dir / "city_database.csv"
    city_slim.to_parquet(city_parquet, index=False)
    city_slim.to_csv(city_csv, index=False)
    log(f"Saved slim city database ({len(city_slim):,} cities):\n  {city_parquet}\n  {city_csv}")

    log("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

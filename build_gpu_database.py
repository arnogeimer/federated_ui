#!/usr/bin/env python3
"""
build_gpu_database.py

Scrape the AI-Benchmark "Deep Learning" ranking and save a per-GPU compute
trace as out/gpu_compute_database.{csv,parquet}.

Each row is one device. Columns are per-network inference and training
times in milliseconds (e.g. `mobilenet_v2_inf_ms`, `mobilenet_v2_train_ms`),
plus `ai_score` as an overall summary.

Example:
    uv run --extra build python build_gpu_database.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

URL = "https://ai-benchmark.com/ranking_deeplearning_detailed.html"
OUT_DIR = Path(__file__).parent / "out"


def snake(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def flatten_columns(cols: pd.MultiIndex) -> list[str]:
    """Turn (network, resolution, batch, 'inf, ms') tuples into clean names."""
    flat: list[str] = []
    for network, _res, _batch, phase in cols:
        if network in {"Network", "TF Build", "AI-Score"}:
            flat.append(snake(network))
            continue
        kind = "inf" if "inf" in str(phase) else "train"
        flat.append(f"{snake(network)}_{kind}_ms")

    # The page lists some networks at multiple resolutions (e.g. SRCNN at 512
    # and 1536). Keep the first occurrence, suffix the rest so we can drop them.
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in flat:
        n = seen.get(c, 0)
        out.append(c if n == 0 else f"{c}__dup{n}")
        seen[c] = n + 1
    return out


def main() -> None:
    print(f"Fetching {URL}")
    df = pd.read_html(URL)[0]
    df.columns = flatten_columns(df.columns)

    # The first few rows are leftover header metadata (resolution / batch /
    # model / blank). Real device rows have non-empty alphanumeric names.
    df = df[df["network"].astype(str).str.match(r"^[A-Za-z]")].copy()
    df = df.rename(columns={"network": "device"})

    # Drop the duplicate-resolution columns we marked above.
    df = df.loc[:, ~df.columns.str.contains(r"__dup\d+$")]

    # Coerce timing columns to numeric.
    time_cols = [c for c in df.columns if c.endswith("_ms")]
    for c in time_cols + ["ai_score"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("ai_score", ascending=False, na_position="last").reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "gpu_compute_database.csv"
    parquet_path = OUT_DIR / "gpu_compute_database.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)

    print(f"Saved {len(df):,} devices × {len(df.columns)} columns")
    print(f"  {csv_path}")
    print(f"  {parquet_path}")


if __name__ == "__main__":
    main()

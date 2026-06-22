"""plot_cities.py

Paper figures showing the 240 RIPE-anchor-reachable cities used as candidate
FL clients:
  - cities_density.{pdf,png}: Gaussian density heatmap on a world map.
  - cities_speeds.{pdf,png}:  side-by-side download / upload (Ookla Q4 2024).

    uv run --extra build python paper/plot_cities.py
"""

from __future__ import annotations

from pathlib import Path

import geodatasets
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from shapely.geometry import Point

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "out"
PLOTS_DIR = Path(__file__).parent / "plots"

# Density-plot knobs.
SIGMA_M = 300_000              # per-city Gaussian σ in metres
DENSITY_VMIN = 0.025           # LogNorm vmin
DENSITY_VMAX = 3.0             # LogNorm vmax

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "transparent_red",
    [
        (1.0, 1.0, 1.0, 0.0),   # 0 → fully transparent
        (1.0, 0.85, 0.7, 0.7),
        (0.93, 0.4, 0.2, 0.9),
        (0.55, 0.0, 0.0, 1.0),  # max → deep red
    ],
)


def _load(target_crs: str = "ESRI:54030"):
    """Load cities + world basemap reprojected to `target_crs` (Robinson by default)."""
    cities = pd.read_csv(OUT_DIR / "city_database.csv")
    cities_gdf = gpd.GeoDataFrame(
        cities,
        geometry=[Point(lon, lat) for lon, lat in zip(cities["lon"], cities["lat"])],
        crs="EPSG:4326",
    )
    world = gpd.read_file(geodatasets.get_path("naturalearth.land"))
    return cities_gdf.to_crs(target_crs), world.to_crs(target_crs)


def plot_density() -> None:
    cities_r, world_r = _load()

    xmin, ymin, xmax, ymax = world_r.total_bounds
    nx, ny = 1200, 600
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    xx, yy = np.meshgrid(xs, ys)

    H = np.zeros_like(xx, dtype=np.float32)
    inv = 1.0 / (2.0 * SIGMA_M * SIGMA_M)
    for x0, y0 in zip(cities_r.geometry.x.to_numpy(), cities_r.geometry.y.to_numpy()):
        H += np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) * inv)

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    im = ax.imshow(
        H,
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        cmap=DENSITY_CMAP,
        interpolation="bilinear",
        alpha=0.95,
        norm=LogNorm(vmin=DENSITY_VMIN, vmax=DENSITY_VMAX),
        zorder=1,
    )
    world_r.plot(ax=ax, facecolor="none", edgecolor="#9aa3ad", linewidth=0.4, zorder=2)

    ax.set_axis_off()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_title(
        f"Federation candidate pool: {len(cities_r)} cities — Gaussian density "
        f"(σ = {SIGMA_M/1000:g} km)",
        fontsize=10,
    )

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                        fraction=0.04, pad=0.01, aspect=40, shrink=0.55)
    cbar.set_label("relative density (log)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(PLOTS_DIR / "cities_density.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cities_density.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_speeds() -> None:
    cities_r, world_r = _load()
    xmin, ymin, xmax, ymax = world_r.total_bounds

    norm = LogNorm(vmin=5, vmax=1000)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=300)
    panels = [
        (axes[0], "avg_download_mbps", "Download"),
        (axes[1], "avg_upload_mbps",   "Upload"),
    ]

    sc = None
    for ax, col, label in panels:
        world_r.plot(ax=ax, color="#e8eaed", edgecolor="#cfd3d6", linewidth=0.3)
        sc = ax.scatter(
            cities_r.geometry.x, cities_r.geometry.y,
            c=cities_r[col],
            s=10,
            cmap="viridis",
            norm=norm,
            edgecolor="black",
            linewidth=0.15,
            alpha=0.95,
        )
        ax.set_axis_off()
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_title(label, fontsize=11)

    fig.suptitle(
        f"Federation candidate pool: {len(cities_r)} cities — Ookla mean speed (Mbps, log scale)",
        fontsize=10, y=0.97,
    )
    cbar = fig.colorbar(
        sc, ax=axes, orientation="horizontal",
        fraction=0.04, pad=0.02, aspect=50, shrink=0.6,
    )
    cbar.set_label("Mbps (log)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(PLOTS_DIR / "cities_speeds.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cities_speeds.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_map() -> None:
    """World map of the candidate cities, coloured by mean download speed."""
    cities_r, world_r = _load()
    cities_df = pd.read_csv(OUT_DIR / "city_database.csv")
    xmin, ymin, xmax, ymax = world_r.total_bounds

    fig, ax_map = plt.subplots(figsize=(5.4, 2.9), dpi=300)
    world_r.plot(ax=ax_map, color="#f1f3f5", edgecolor="#c8cdd2", linewidth=0.3)
    sc = ax_map.scatter(
        cities_r.geometry.x, cities_r.geometry.y,
        c=cities_df["avg_download_mbps"], s=14,
        cmap="viridis", norm=LogNorm(vmin=10, vmax=1000),
        edgecolor="black", linewidth=0.2, alpha=0.95,
    )
    ax_map.set_axis_off()
    ax_map.set_xlim(xmin, xmax); ax_map.set_ylim(ymin, ymax)
    cbar = fig.colorbar(sc, ax=ax_map, orientation="horizontal",
                        fraction=0.04, pad=0.02, aspect=40, shrink=0.45)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(PLOTS_DIR / "cities_map.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cities_map.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_bandwidth_cdf() -> None:
    """CDF of mean download speed across the candidate cities."""
    cities_df = pd.read_csv(OUT_DIR / "city_database.csv")
    dl = cities_df["avg_download_mbps"].to_numpy()

    fig, ax_bw = plt.subplots(figsize=(3.4, 2.9), dpi=300)
    ys = np.arange(1, len(dl) + 1) / len(dl)
    ax_bw.step(np.sort(dl), ys, color="#c0392b", linewidth=1.4)
    ax_bw.set_xscale("log")
    ax_bw.set_xlim(5, 2000)
    ax_bw.set_ylim(0, 1)
    ax_bw.set_xlabel("download (Mbps)", fontsize=9)
    ax_bw.tick_params(labelsize=8)
    ax_bw.grid(True, alpha=0.3)

    fig.savefig(PLOTS_DIR / "cities_bandwidth_cdf.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cities_bandwidth_cdf.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_rtt_hist() -> None:
    """Histogram of pairwise RTT across the mesh."""
    mesh = pd.read_csv(OUT_DIR / "ping_mesh_database.csv")
    rtt = mesh["latency_ms"].to_numpy()

    fig, ax_rtt = plt.subplots(figsize=(3.4, 2.9), dpi=300)
    bins = np.logspace(np.log10(1), np.log10(rtt.max() * 1.05), 50)
    ax_rtt.hist(rtt, bins=bins, color="#1f6f9c", edgecolor="white", linewidth=0.3)
    ax_rtt.set_xscale("log")
    ax_rtt.set_xlabel("latency (ms)", fontsize=9)
    ax_rtt.tick_params(labelsize=8)
    ax_rtt.grid(True, alpha=0.3)
    median = np.median(rtt)
    ax_rtt.axvline(median, color="black", linewidth=0.8, linestyle="--", alpha=0.6)

    fig.savefig(PLOTS_DIR / "cities_rtt_hist.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "cities_rtt_hist.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_density()
    plot_speeds()
    plot_map()
    plot_bandwidth_cdf()
    plot_rtt_hist()
    for p in sorted(PLOTS_DIR.glob("cities_*.png")):
        print(f"saved {p}")


if __name__ == "__main__":
    main()

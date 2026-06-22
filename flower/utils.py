"""City-level bandwidth + ping lookups, and GPU compute lookups, against the
CSVs in /out."""

import csv
import hashlib
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).parent.parent / "out"

# MobileNet-V2 is the smallest image classifier in the AI-Benchmark trace, so
# its training time is the closest proxy for our small CIFAR-10 ConvNet step.
COMPUTE_NETWORK = "mobilenet_v2_train_ms"

# Visualization scaling: stretches phase durations to make scheduler differences
# visible on the dashboard.
TRANSFER_SCALE = 0.5
COMPUTE_SCALE = 10.0

# Pareto multiplier added to each client's compute time to model real-world
# heterogeneity (thermal throttling, background load, contention). Shape `a`
# controls the tail: smaller = heavier (more extreme stragglers). At a=2 the
# mean is 2.0 with frequent 3-5× outliers.
PARETO_SHAPE = 2.0

_cities: dict[str, dict] | None = None
_pings: dict[tuple[str, str], dict] | None = None
_gpus: dict[str, dict] | None = None


def _load_cities() -> dict[str, dict]:
    global _cities
    if _cities is None:
        with open(OUT_DIR / "city_database.csv", newline="") as f:
            _cities = {row["city"]: row for row in csv.DictReader(f)}
    return _cities


def _load_pings() -> dict[tuple[str, str], dict]:
    global _pings
    if _pings is None:
        _pings = {}
        with open(OUT_DIR / "ping_mesh_database.csv", newline="") as f:
            for row in csv.DictReader(f):
                _pings[(row["source_city_id"], row["target_city_id"])] = {
                    "latency_ms":   float(row["latency_ms"]),
                    "handshake_ms": float(row["handshake_ms"]),
                }
    return _pings


def bandwidth(city: str) -> dict:
    """`{download_mbps, upload_mbps}` for `city`."""
    row = _load_cities()[city]
    return {
        "download_mbps": float(row["avg_download_mbps"]),
        "upload_mbps":   float(row["avg_upload_mbps"]),
    }


def _ping_row(a: str, b: str) -> dict:
    """Symmetric mesh lookup: the mesh is directional (RIPE probe → anchor),
    so cities with no probe only show up as targets. Try both directions."""
    cities = _load_cities()
    pings = _load_pings()
    a_id = cities[a]["city_id"]
    b_id = cities[b]["city_id"]
    row = pings.get((a_id, b_id)) or pings.get((b_id, a_id))
    if row is None:
        raise KeyError(f"no mesh entry between {a!r} and {b!r}")
    return row


def rtt_ms(source_city: str, target_city: str) -> float:
    """Median network RTT in ms between two cities."""
    return _ping_row(source_city, target_city)["latency_ms"]


def handshake_ms(source_city: str, target_city: str) -> float:
    """Estimated TCP + TLS handshake cost in ms between two cities."""
    return _ping_row(source_city, target_city)["handshake_ms"]


def _load_gpus() -> dict[str, dict]:
    global _gpus
    if _gpus is None:
        with open(OUT_DIR / "gpu_compute_database.csv", newline="") as f:
            _gpus = {row["device"]: row for row in csv.DictReader(f)}
    return _gpus


def compute_ms(hardware: str, network: str = COMPUTE_NETWORK) -> float:
    """Per-step training time in ms for `hardware`, using `network` as the
    benchmark proxy. Defaults to MobileNet-V2 training time."""
    return float(_load_gpus()[hardware][network]) * COMPUTE_SCALE


def transfer_ms(client_id: str, byte_size: int, direction: str) -> float:
    """Time in ms to move `byte_size` bytes between client and server.

    direction = 'down' (server→client) or 'up' (client→server). Bottleneck
    is the slower side of the link plus a handshake penalty.
    """
    from .config import load_cfg
    cfg = load_cfg()
    my_city = cfg[client_id]["city"]
    server_city = cfg["server"]["city"]
    cl = bandwidth(my_city)
    sv = bandwidth(server_city)
    hs = handshake_ms(server_city, my_city)
    if direction == "down":
        mbps = min(sv["upload_mbps"], cl["download_mbps"])
    elif direction == "up":
        mbps = min(cl["upload_mbps"], sv["download_mbps"])
    else:
        raise ValueError(f"direction must be 'down' or 'up', got {direction!r}")
    megabits = byte_size * 8 / 1_000_000
    return (hs + (megabits / mbps) * 1000.0) * TRANSFER_SCALE


def _compute_jitter(client_id: str) -> float:
    """Deterministic Pareto(>=1) multiplier per client. Same seed for the
    lifetime of the process, so a given client's compute time is stable
    across rounds — but the spread across clients is heavy-tailed."""
    seed = int(client_id.split("_")[1])
    return float(np.random.default_rng(seed).pareto(PARETO_SHAPE) + 1.0)


def round_phases(client_id: str, model_bytes: int) -> dict[str, float]:
    """Per-phase timing estimate (ms) for one training round on `client_id`."""
    from .config import load_cfg
    hardware = load_cfg()[client_id]["hardware"]
    return {
        "download_ms": transfer_ms(client_id, model_bytes, "down"),
        "compute_ms":  compute_ms(hardware) * _compute_jitter(client_id),
        "upload_ms":   transfer_ms(client_id, model_bytes, "up"),
    }

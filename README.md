# FL Dashboard

Conference-demo dashboard for federated learning: a 3D globe with clickable
client nodes and animated arcs streaming gradient updates back to the
aggregator, plus live global-model metrics.

```
backend/   FastAPI websocket + FL training simulator
frontend/  Vite + React + Globe.gl
```

## Run

Two terminals.

**Backend** (Python ≥ 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend** (Node ≥ 20):

```bash
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173.

## Federation config

`federation.toml` at the root is the single source of truth for federation
topology: the server's location, every client's location + datapoint count +
hardware reference, and the catalog of hardware profiles. The simulator,
`populate_db.py`, and the real Flower run all read it.

Hardware profiles drive **simulated compute** — each client's per-phase
timings are derived as:

- `download_ms` / `upload_ms` ← `model_size_mb` and `network_mbps`
- `preprocess_ms` ← linear in `samples`
- `train_ms` ← `samples` × `train_ms_per_1k_samples`

In `flower` mode, real training runs (capped to a few batches so it's fast),
then the client sleeps to pad up to the simulated target. Slow profiles look
slow on the dashboard even though everything is on one machine.

## Data sources

The backend reads from one of two sources, picked by `FL_SOURCE`:

- `FL_SOURCE=simulator` (default) — in-process simulator, no DB.
- `FL_SOURCE=db` — polls `fl.db` (SQLite) for new rows; this is the mode you
  use when Flower is writing.

### DB mode (toy simulator writer)

```bash
# 1. populate the DB with simulated data (stand-in for Flower):
uv run python -m backend.populate_db

# 2. in another terminal, run the backend in DB mode:
FL_SOURCE=db uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### DB mode (real Flower + CIFAR-10)

Heavier — installs PyTorch + Flower + Ray (~2 GB):

```bash
uv sync --extra flower

# terminal 1: real federation writes to fl.db
uv run --extra flower python -m flower.sim

# terminal 2: backend in DB mode
FL_SOURCE=db uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

First run downloads CIFAR-10 (~170 MB) via `flwr-datasets`. Defaults are
10 clients × 40% participation × 20 rounds on CPU; tweak in
`flower/sim.py`.

### Schema (`backend/db.py`)

- `clients` — id, city, lat/lon, samples, hardware (JSON: gpu/ram/arch)
- `rounds` — round_id, started_at, ended_at, accuracy, loss
- `round_participants` — per (round, client) totals: phase timings, local_acc, grad_norm
- `phase_events` — per-phase boundaries for live animation

### Wiring your own Flower strategy

Integration is one DB call per client per round; the dashboard derives the
rest.

```python
# client.fit():
db.write_participant(conn, round_id, client_id, timings, local_acc, grad_norm)
```

Server-side is plain FedAvg with `on_fit_config_fn=lambda r: {"server_round": r}`
so the client knows what round it's writing. No custom strategy.

The backend (`backend/db_source.py`) polls `round_participants` and
synthesizes everything the frontend needs:

- `round_start` — emitted when the first row for a new `round_id` lands.
- `client_phase` × 4 — replayed from the row's `download_ms` /
  `preprocess_ms` / `train_ms` / `upload_ms`, with `asyncio.sleep` between
  them so the per-phase animation looks live.
- `client_update` — after the replay finishes.
- `round_end` — when round R+1's first row lands, R is closed; global
  accuracy = unweighted mean of R's participants' `local_acc`.

Global accuracy + loss come from a server-side `evaluate_fn` passed to
FedAvg. It evaluates the aggregated model on the CIFAR-10 test split and
makes one `db.write_round(conn, round_id, acc, loss)` call per round — the
backend reads `rounds` and emits `round_end` from there.

Phase durations come from `federation.phase_durations_ms` — a placeholder
that you'll later swap for a DB-backed lookup of measured up/down/ping.

The websocket protocol is unchanged — `db_source.py` translates rows back into
`round_start` / `client_phase` / `client_update` / `round_end` events.

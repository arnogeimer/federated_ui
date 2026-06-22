# FL Dashboard

Live visualisation of a Flower federated-learning simulation.

```
flower/        Flower CIFAR-10 simulation + SQLite writer
frontend/     React + Vite dashboard (reads from /runs, renders map)
runs/         Archived per-scheduler runs (one .db per scheduler)
out/          The network mesh: Ookla city DB + RIPE Atlas ping mesh (built by
              build_city_latency_databases.py)
federation.toml   server + client cities, hardware tags, scheduler choice
```

## Run

**1. Federation** (Python ≥ 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
uv run python run_all.py
```

Runs the simulation once per scheduler and writes one `.db` per run into `runs/`.

**2. Dashboard** (Node ≥ 18):

```bash
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>. Joins the topology (`federation.toml` + `out/`) with the recorded runs in `runs/` and renders them.

## Schedulers


| name | summary |
|---|---|
| `all` | all clients train every round (baseline upper bound on cost) |
| `random` | uniform random K clients |
| `random_variable` | uniform random K in [4, 12], then K random clients |
| `fastest` | K with lowest expected round delay (latency-greedy) |
| `slowest` | K with highest expected round delay (worst-case demo) |
| `round_robin` | sliding window of K, advanced by K each round |
| `power_of_choice` | sample 2K candidates, pick K with highest loss |
| `tifl` | tier-based, fairness-aware (Chai et al. 2020) |
| `oort` | utility-scored, epsilon-greedy (Lai et al. 2021) |

## Building the city + ping databases

The CSVs in `out/` were produced by:

```bash
uv sync --extra build
uv run --extra build python build_city_latency_databases.py
```

Defaults: Ookla 2024 Q4 fixed broadband, 25 km city radius, ≥100 tests per
city, RIPE Atlas anchor mesh with RTT ≤ 2 s. See
`build_city_latency_databases.py --help` for knobs.

## Schema (`flower/db.py`)

One table, `rounds`, primary-keyed on `(round_id, entity_id)` where
`entity_id` is `"server"` or a client id like `"client_0"`:

| column | written by |
|---|---|
| `download_ms`, `upload_ms`, `compute_ms` | client (modelled transfer + dummy compute) |
| `accuracy`, `loss` | server (centralised eval on CIFAR-10 test split) and client (local val) |
| `samples` | client (`len(train_dl.dataset)`) |
| `written_at` | every write |

WAL mode lets the dashboard read consistent snapshots while the federation
keeps appending — the only synchronisation between producer and consumer.


"""Single-process FL simulation loop. No Flower runtime, no Ray actors —
just a round-by-round loop that picks clients via the configured scheduler,
runs local training, FedAvg-aggregates, and persists per-round metrics to
the dashboard DB.

    uv run python -m flower.sim
"""

import torch
from flwr.server.strategy.aggregate import aggregate

from . import db
from .client import CifarClient
from .config import load_cfg
from .selector import build_selector
from .task import Net, get_params, load_test_set, set_params, test

N_ROUNDS = 35
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    cfg = load_cfg()
    client_ids = sorted(
        (k for k in cfg if k.startswith("client_")),
        key=lambda k: int(k.split("_")[1]),
    )
    n_clients = len(client_ids)

    clients = [CifarClient(cid, i, n_clients) for i, cid in enumerate(client_ids)]
    global_params = get_params(Net())
    selector = build_selector(n_clients, N_ROUNDS)

    eval_model = Net().to(DEVICE)
    test_dl = load_test_set()

    for r in range(1, N_ROUNDS + 1):
        picks = selector.select()
        print(f"[round {r:>2}] picked {picks}")

        fit_results: list[tuple[list, int]] = []
        losses: dict[int, float] = {}
        samples: dict[int, int] = {}

        for pid in picks:
            params, n_train, m = clients[pid].fit(global_params, r)
            db.write_round(
                int(m["server_round"]),
                str(m["client_id"]),
                float(m["download_ms"]),
                float(m["upload_ms"]),
                float(m["compute_ms"]),
                accuracy=float(m["accuracy"]),
                loss=float(m["loss"]),
                samples=int(m["samples"]),
                model_bytes=int(m["model_bytes"]),
            )
            fit_results.append((params, n_train))
            losses[pid] = float(m["loss"])
            samples[pid] = int(m["samples"])

        global_params = aggregate(fit_results)
        selector.update(losses, samples)

        set_params(eval_model, global_params)
        global_loss, global_acc = test(eval_model, test_dl, DEVICE)
        db.write_round(
            round_id=r,
            entity_id="server",
            download_ms=0.0, upload_ms=0.0, compute_ms=0.0,
            accuracy=float(global_acc),
            loss=float(global_loss),
        )
        print(f"[round {r:>2}] global acc={global_acc:.3f} loss={global_loss:.3f}")


if __name__ == "__main__":
    main()

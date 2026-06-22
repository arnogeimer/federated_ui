import torch

from . import utils
from .task import Net, get_params, load_partition, set_params, test, train

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CifarClient:
    """One simulated FL client. Lazy-loads its CIFAR-10 partition; `fit()`
    trains for one epoch and returns updated weights, sample count, and the
    per-phase timing/accuracy/loss metrics the dashboard records."""

    def __init__(self, client_id: str, partition_id: int, n_partitions: int) -> None:
        self.client_id = client_id
        self.partition_id = partition_id
        self.n_partitions = n_partitions
        self.model = Net().to(DEVICE)
        self.train_dl = None
        self.val_dl = None

    def _ensure(self) -> None:
        if self.train_dl is None:
            self.train_dl, self.val_dl = load_partition(self.partition_id, self.n_partitions)

    def fit(self, parameters, server_round: int):
        self._ensure()
        in_bytes = sum(p.nbytes for p in parameters)
        in_phases = utils.round_phases(self.client_id, in_bytes)

        set_params(self.model, parameters)
        train(self.model, self.train_dl, 1, DEVICE)
        loss, acc = test(self.model, self.val_dl, DEVICE)

        out_params = get_params(self.model)
        out_bytes = sum(p.nbytes for p in out_params)
        upload_ms = utils.transfer_ms(self.client_id, out_bytes, "up")

        n_train = len(self.train_dl.dataset)
        return out_params, n_train, {
            "server_round": server_round,
            "client_id": self.client_id,
            "accuracy": float(acc),
            "loss": float(loss),
            "samples": n_train,
            "compute_ms": in_phases["compute_ms"],
            "download_ms": in_phases["download_ms"],
            "upload_ms": upload_ms,
            "model_bytes": out_bytes,
        }

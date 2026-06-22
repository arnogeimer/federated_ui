"""CIFAR-10 model + dataset partitioning + train/test."""

from collections import OrderedDict

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner

# Label-skew strength for the Dirichlet partitioner. Lower = more non-IID
# (one client's slice gets dominated by a few classes); 0.5 is a typical demo
# value showing visible heterogeneity without isolating any single class.
DIRICHLET_ALPHA = 0.5


def Net() -> nn.Module:
    """ResNet-18 from timm, randomly initialised, 10-class head."""
    return timm.create_model("resnet18", pretrained=False, num_classes=10, in_chans=3)


_TRANSFORM = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
_fds: FederatedDataset | None = None


def _get_fds(n_partitions: int) -> FederatedDataset:
    global _fds
    if _fds is None:
        _fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={
                "train": DirichletPartitioner(
                    num_partitions=n_partitions,
                    partition_by="label",
                    alpha=DIRICHLET_ALPHA,
                    seed=42,
                ),
            },
        )
    return _fds


_test_dl: DataLoader | None = None


def load_test_set(batch_size: int = 64) -> DataLoader:
    """CIFAR-10 centralized test split, for server-side evaluation.

    Loaded directly via `datasets` rather than `FederatedDataset` so it
    doesn't lock the FDS singleton to a single partition before clients
    request their own n-way split."""
    global _test_dl
    if _test_dl is None:
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar10", split="test")

        def apply(batch):
            batch["img"] = [_TRANSFORM(img) for img in batch["img"]]
            return batch

        _test_dl = DataLoader(ds.with_transform(apply), batch_size=batch_size)
    return _test_dl


def load_partition(partition_id: int, n_partitions: int, batch_size: int = 32):
    part = _get_fds(n_partitions).load_partition(partition_id, "train")

    def apply(batch):
        batch["img"] = [_TRANSFORM(img) for img in batch["img"]]
        return batch

    part = part.with_transform(apply)
    split = part.train_test_split(test_size=0.2, seed=42)
    return (
        DataLoader(split["train"], batch_size=batch_size, shuffle=True),
        DataLoader(split["test"], batch_size=batch_size),
    )


def train(
    model: nn.Module,
    dl: DataLoader,
    epochs: int,
    device: torch.device,
) -> None:
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loss = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for i, batch in enumerate(dl):
            x, y = batch["img"].to(device), batch["label"].to(device)
            opt.zero_grad()
            loss(model(x), y).backward()
            opt.step()


def test(model: nn.Module, dl: DataLoader, device: torch.device) -> tuple[float, float]:
    loss = nn.CrossEntropyLoss()
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for batch in dl:
            x, y = batch["img"].to(device), batch["label"].to(device)
            out = model(x)
            loss_sum += loss(out, y).item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def get_params(model: nn.Module) -> list:
    return [v.cpu().numpy() for v in model.state_dict().values()]


def set_params(model: nn.Module, params: list) -> None:
    sd = OrderedDict(
        (k, torch.tensor(v)) for k, v in zip(model.state_dict().keys(), params)
    )
    model.load_state_dict(sd, strict=True)

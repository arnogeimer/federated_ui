"""Plain client selector. Wraps `algorithms.TiFL` and `algorithms.oort_select`
behind a uniform interface so `sim.py` can call `.select()` / `.update()` each
round without caring which scheduler is active."""

from __future__ import annotations

import numpy as np

from . import utils
from .algorithms import (
    TiFL,
    fastest_select,
    oort_select,
    power_of_choice_select,
    random_select,
    random_variable_select,
    round_robin_select,
    slowest_select,
)


_KINDS = {"all", "tifl", "oort", "random", "random_variable", "fastest",
          "slowest", "power_of_choice", "round_robin"}
from .config import load_cfg
from .task import Net


def _build_phases(n_clients: int) -> dict[int, dict[str, float]]:
    """Per-client phase timings in ms, keyed by partition id."""
    net = Net()
    model_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    return {i: utils.round_phases(f"client_{i}", model_bytes) for i in range(n_clients)}


class Selector:
    """`.select()` returns the partition ids participating this round.
    `.update(losses, samples)` feeds back per-client metrics from the round."""

    def __init__(self, kind: str, num_select: int, n_rounds: int, n_clients: int,
                 rng_seed: int = 0):
        if kind not in _KINDS:
            raise ValueError(f"unknown scheduler {kind!r}; use one of {sorted(_KINDS)}")
        self.kind = kind
        self.indices = list(range(n_clients))
        self.phases = _build_phases(n_clients)
        self.delays_s = {
            i: (p["download_ms"] + p["compute_ms"] + p["upload_ms"]) / 1000.0
            for i, p in self.phases.items()
        }
        self.losses: dict[int, float] = {}
        self.samples: dict[int, int] = {}
        self.rng = np.random.default_rng(rng_seed)
        self.round = 0
        self.num_select = n_clients if kind == "all" else min(num_select, n_clients)
        if kind == "tifl":
            self.tifl = TiFL(self.indices, self.delays_s, n_rounds, self.num_select)

        print(f"[Selector] {kind}, picking {self.num_select}/{n_clients} per round")
        for cid in self.indices:
            p = self.phases[cid]
            print(
                f"  client_{cid:>2}: round = {self.delays_s[cid]:5.2f}s  "
                f"(↓ {p['download_ms']/1000:.2f}s  "
                f"∙ {p['compute_ms']/1000:.2f}s  "
                f"↑ {p['upload_ms']/1000:.2f}s)"
            )

    def select(self) -> list[int]:
        self.round += 1
        if self.kind == "tifl":
            return self.tifl.select(self.num_select, self.rng)
        if self.kind == "oort":
            return oort_select(
                self.indices, self.delays_s, self.losses, self.samples,
                self.num_select, rng=self.rng,
            )
        if self.kind == "random":
            return random_select(self.indices, self.num_select, self.rng)
        if self.kind == "random_variable":
            return random_variable_select(self.indices, self.rng)
        if self.kind == "fastest":
            return fastest_select(self.indices, self.delays_s, self.num_select)
        if self.kind == "slowest":
            return slowest_select(self.indices, self.delays_s, self.num_select)
        if self.kind == "power_of_choice":
            return power_of_choice_select(
                self.indices, self.losses, self.num_select, rng=self.rng,
            )
        if self.kind == "round_robin":
            return round_robin_select(self.indices, self.num_select, self.round)
        return list(self.indices)  # "all"

    def update(self, losses: dict[int, float], samples: dict[int, int]) -> None:
        self.losses.update(losses)
        self.samples.update(samples)
        if self.kind == "tifl":
            self.tifl.update_losses(self.losses)


def build_selector(n_clients: int, n_rounds: int) -> Selector:
    """Read scheduler config from federation.toml."""
    cfg = load_cfg()
    kind = str(cfg.get("scheduler", "all"))
    num_select = int(cfg.get("num_select", n_clients))
    return Selector(kind, num_select, n_rounds, n_clients)

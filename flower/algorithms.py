"""TiFL and Oort client selection algorithms.
"""

import math
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# TiFL
# ---------------------------------------------------------------------------

@dataclass
class _Tier:
    client_ids: list[int]
    probability: float
    credits: int
    mean_loss: float = 1.0


class TiFL:
    """Tier-based Federated Learning client selector.
    """

    def __init__(
        self,
        client_ids: list[int],
        delays: dict[int, float],
        num_rounds: int,
        num_select: int,
    ):
        sorted_ids = sorted(client_ids, key=lambda c: delays[c])
        n = len(sorted_ids)

        # Number of tiers — same heuristic as the reference implementation
        raw_m = n / max(1, num_select)
        if raw_m < 1:
            m = 1
        elif raw_m < 5:
            m = max(1, math.floor(raw_m))
        elif raw_m <= 10:
            m = 5
        else:
            m = 10

        credits = math.ceil(num_rounds / m)
        chunk = math.ceil(n / m)

        self.tiers: list[_Tier] = []
        for i in range(m):
            members = sorted_ids[i * chunk: (i + 1) * chunk]
            if members:
                self.tiers.append(_Tier(
                    client_ids=members,
                    probability=1.0 / m,
                    credits=credits,
                ))

        self._normalize()

        print(f"[TiFL] {len(self.tiers)} tiers, {credits} credits/tier")
        for i, t in enumerate(self.tiers):
            d_lo = delays[t.client_ids[0]]
            d_hi = delays[t.client_ids[-1]]
            print(f"  Tier {i}: {len(t.client_ids)} clients, "
                  f"delay=[{d_lo:.1f}, {d_hi:.1f}]s")

    def select(self, num_select: int, rng: np.random.Generator) -> list[int]:
        """Sample one tier (weighted by probability/credits) and pick clients."""
        eligible = [t for t in self.tiers if t.credits > 0]
        if not eligible:
            # All credits spent — reset uniformly for remaining rounds
            for t in self.tiers:
                t.credits = 1
            eligible = list(self.tiers)

        probs = np.array([t.probability for t in eligible])
        probs = probs / probs.sum()
        chosen_tier = eligible[rng.choice(len(eligible), p=probs)]
        chosen_tier.credits -= 1

        k = min(num_select, len(chosen_tier.client_ids))
        return rng.choice(chosen_tier.client_ids, size=k, replace=False).tolist()

    def update_losses(self, client_losses: dict[int, float]) -> None:
        """Reweight tier selection probabilities by mean per-tier loss."""
        for tier in self.tiers:
            losses = [client_losses[c] for c in tier.client_ids if c in client_losses]
            if losses:
                tier.mean_loss = float(np.mean(losses))

        total = sum(t.mean_loss for t in self.tiers)
        if total > 0:
            for t in self.tiers:
                t.probability = t.mean_loss / total
            self._normalize()

    def _normalize(self) -> None:
        total = sum(t.probability for t in self.tiers)
        if total > 0:
            for t in self.tiers:
                t.probability /= total


# ---------------------------------------------------------------------------
# Oort
# ---------------------------------------------------------------------------

def oort_select(
    client_ids: list[int],
    delays: dict[int, float],
    losses: dict[int, float],
    num_samples: dict[int, int],
    num_select: int,
    alpha: float = 1.0,
    semi_period: float | None = None,
    epsilon: float = 0.1,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Select clients using Oort utility scoring with epsilon-greedy exploration.
    """
    if semi_period is None:
        semi_period = float(np.median([delays.get(c, 1.0) for c in client_ids]))

    scores = []
    for cid in client_ids:
        delay = max(delays.get(cid, 1.0), 1e-9)
        loss = max(losses.get(cid, 1.0), 1e-9)
        n = max(num_samples.get(cid, 1), 1)

        utility = math.sqrt(loss * n)
        # Normalise penalty by semi_period so the scale matches the utility term
        penalty = (semi_period / delay) ** alpha if delay > semi_period else 1.0
        scores.append(utility * penalty)

    ranked = sorted(zip(scores, client_ids), reverse=True)
    top_ids = [cid for _, cid in ranked]

    # Epsilon-greedy exploration: reserve a fraction of slots for random picks
    # from clients outside the greedy top-k to prevent client starvation.
    if epsilon > 0 and rng is not None and num_select < len(top_ids):
        n_explore = max(1, round(epsilon * num_select))
        n_exploit = num_select - n_explore
        exploit_ids = top_ids[:n_exploit]
        candidates = top_ids[n_exploit:]  # ranked remainder, not fully random
        explore_ids = rng.choice(candidates, size=min(n_explore, len(candidates)), replace=False).tolist()
        return exploit_ids + explore_ids

    return top_ids[:num_select]


# ---------------------------------------------------------------------------
# Simple baselines
# ---------------------------------------------------------------------------

def random_select(
    client_ids: list[int],
    num_select: int,
    rng: np.random.Generator,
) -> list[int]:
    """Uniformly sample `num_select` clients without replacement."""
    k = min(num_select, len(client_ids))
    return rng.choice(client_ids, size=k, replace=False).tolist()


def random_variable_select(
    client_ids: list[int],
    rng: np.random.Generator,
    k_min: int = 4,
    k_max: int = 12,
) -> list[int]:
    """Like `random_select`, but the cohort size also varies per round.
    K is drawn uniformly from [k_min, k_max] (clamped to the federation size),
    then K clients are sampled without replacement."""
    n = len(client_ids)
    lo = min(k_min, n)
    hi = min(k_max, n)
    k = int(rng.integers(lo, hi + 1))
    return rng.choice(client_ids, size=k, replace=False).tolist()


def fastest_select(
    client_ids: list[int],
    delays: dict[int, float],
    num_select: int,
) -> list[int]:
    """Pick the `num_select` clients with the lowest expected round delay.
    Latency-greedy: throughput-optimal but starves slow clients."""
    k = min(num_select, len(client_ids))
    return sorted(client_ids, key=lambda c: delays.get(c, float("inf")))[:k]


def slowest_select(
    client_ids: list[int],
    delays: dict[int, float],
    num_select: int,
) -> list[int]:
    """Pick the `num_select` slowest clients. Worst-case baseline showing the
    straggler problem in its most extreme form."""
    k = min(num_select, len(client_ids))
    return sorted(client_ids, key=lambda c: delays.get(c, float("-inf")), reverse=True)[:k]


def power_of_choice_select(
    client_ids: list[int],
    losses: dict[int, float],
    num_select: int,
    rng: np.random.Generator,
    pool_factor: int = 2,
) -> list[int]:
    """Sample `pool_factor * num_select` candidates uniformly, then pick the
    K with highest current loss. Loss-aware, no delay term (Cho et al. 2022)."""
    k = min(num_select, len(client_ids))
    d = min(len(client_ids), pool_factor * k)
    candidates = rng.choice(client_ids, size=d, replace=False).tolist()
    candidates.sort(key=lambda c: losses.get(c, 1.0), reverse=True)
    return candidates[:k]


def round_robin_select(
    client_ids: list[int],
    num_select: int,
    round_idx: int,
) -> list[int]:
    """Cycle through `client_ids` `num_select` at a time, wrapping. Deterministic
    fairness baseline. `round_idx` is 1-based."""
    n = len(client_ids)
    k = min(num_select, n)
    start = ((round_idx - 1) * k) % n
    end = start + k
    if end <= n:
        return list(client_ids[start:end])
    return list(client_ids[start:]) + list(client_ids[:end - n])

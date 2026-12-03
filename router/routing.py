"""Threshold routing, baselines and the metrics that compare them."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from router.cost import routed_cost

ACCURACY_SHARE = 0.90
COST_LIMIT = 0.60
# Far more than the 1000 asked for: with fewer, verdicts at the interval's edge flip by seed.
DRAWS = 200_000
MIN_FOR_INTERVAL = 30


@dataclass
class Questions:
    """Per-question correctness and normalised cost of both models on one question set."""

    small_ok: np.ndarray
    large_ok: np.ndarray
    small_cost: np.ndarray
    large_cost: np.ndarray


def curve(q: Questions, p: np.ndarray, mode: str, overhead: np.ndarray | float = 0.0) -> pd.DataFrame:
    """Accuracy and cost for every distinct threshold, from all-large to all-small."""
    thresholds = np.concatenate([[np.inf], np.unique(p)[::-1]])
    rows = [operating_point(q, p, t, mode, overhead) for t in thresholds]
    return pd.DataFrame(rows)


def operating_point(q: Questions, p: np.ndarray, threshold: float, mode: str,
                    overhead: np.ndarray | float = 0.0) -> dict:
    """Route to small when p >= threshold and report what that gives."""
    to_small = p >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(np.where(to_small, q.small_ok, q.large_ok).mean()),
        "cost": routed_cost(q.small_cost, q.large_cost, to_small, mode, overhead),
        "share_small": float(to_small.mean()),
    }


def pick_threshold(val_curve: pd.DataFrame, large_accuracy: float) -> float:
    """The cheapest threshold that keeps the required share of large-model accuracy."""
    good = val_curve[val_curve["accuracy"] >= ACCURACY_SHARE * large_accuracy - 1e-12]
    return float(good.sort_values(["cost", "threshold"]).iloc[0]["threshold"])


def baselines(q: Questions) -> dict[str, tuple[float, float]]:
    """(accuracy, cost) of always-small, always-large and the oracle."""
    # The oracle pays for the large model only where that changes the outcome.
    to_small = ~((q.large_ok == 1) & (q.small_ok == 0))
    return {
        "always_small": (float(q.small_ok.mean()), float(q.small_cost.mean())),
        "always_large": (float(q.large_ok.mean()), float(q.large_cost.mean())),
        "oracle": (float(np.where(to_small, q.small_ok, q.large_ok).mean()),
                   float(np.where(to_small, q.small_cost, q.large_cost).mean())),
    }


def large_fraction(q: Questions, cost: float) -> float:
    """Share a random pre-router must send to large to spend this much on average."""
    low, high = q.small_cost.mean(), q.large_cost.mean()
    return float(np.clip((cost - low) / (high - low), 0.0, 1.0))


def random_expected(q: Questions, cost: float | np.ndarray) -> np.ndarray:
    """Expected accuracy of random routing at a given cost."""
    low, high = q.small_cost.mean(), q.large_cost.mean()
    share = np.clip((np.asarray(cost) - low) / (high - low), 0.0, 1.0)
    return q.small_ok.mean() + share * (q.large_ok.mean() - q.small_ok.mean())


def random_interval(q: Questions, cost: float, draws: int = DRAWS, seed: int = 42) -> tuple[float, float]:
    """95% interval of random routing at this cost; NaN when the set is too small."""
    n = len(q.small_ok)
    if n < MIN_FOR_INTERVAL:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    to_large = round(large_fraction(q, cost) * n)
    gain = q.large_ok - q.small_ok
    # Picking questions at random only matters through how many gain, lose or tie.
    kinds = [int((gain == value).sum()) for value in (1, -1, 0)]
    picked = rng.multivariate_hypergeometric(kinds, to_large, size=draws)
    accuracy = (q.small_ok.sum() + picked[:, 0] - picked[:, 1]) / n
    return tuple(np.percentile(accuracy, [2.5, 97.5]).tolist())


def oracle_curve(q: Questions) -> tuple[np.ndarray, np.ndarray]:
    """Best possible pre-router accuracy at each cost: buy the cheapest rescues first."""
    rescue = (q.large_ok == 1) & (q.small_ok == 0)
    extra = np.sort((q.large_cost - q.small_cost)[rescue])
    cost = q.small_cost.mean() + np.concatenate([[0.0], np.cumsum(extra)]) / len(q.small_ok)
    accuracy = q.small_ok.mean() + np.arange(len(extra) + 1) / len(q.small_ok)
    order = np.argsort(cost)
    return cost[order], np.maximum.accumulate(accuracy[order])


def normalised_area(q: Questions, router_curve: pd.DataFrame) -> float:
    """Area between router and random, as a share of the area between oracle and random."""
    grid = np.linspace(q.small_cost.mean(), q.large_cost.mean(), 500)
    points = router_curve.sort_values("cost")
    router = np.interp(grid, points["cost"], points["accuracy"])
    random = random_expected(q, grid)
    oracle = np.interp(grid, *oracle_curve(q))
    room = (oracle - random).sum()
    return float((router - random).sum() / room) if room > 0 else float("nan")


def success(q: Questions, point: dict) -> dict:
    """Check the proposal's criterion; beating random means clearing its 95% interval."""
    accuracy, cost = point["accuracy"], point["cost"]
    random = float(random_expected(q, cost))
    low, high = random_interval(q, cost)
    share = accuracy / q.large_ok.mean() if q.large_ok.mean() else float("nan")
    within_limits = bool(share >= ACCURACY_SHARE and cost <= COST_LIMIT)
    return {
        "share_of_large_accuracy": float(share),
        "random_accuracy": random,
        "random_low": low,
        "random_high": high,
        "gain_over_random": accuracy - random,
        "above_random_interval": bool(accuracy > high),
        "passes_vs_mean": within_limits and bool(accuracy > random),
        "passes": within_limits and bool(accuracy > high),
    }


def break_even_overhead(q: Questions, point: dict) -> float:
    """Largest extra cost per query at which the point still passes (NaN if it fails now)."""
    now = success(q, point)
    if not now["passes"]:
        return float("nan")
    low, high = q.small_cost.mean(), q.large_cost.mean()
    accuracy, cost = point["accuracy"], point["cost"]
    gain = q.large_ok.mean() - q.small_ok.mean()
    if gain <= 0:
        return float("nan")
    # Cost at which the top of random's interval would catch up with this accuracy.
    margin = now["random_high"] - now["random_accuracy"]
    random_catches_up = low + (accuracy - margin - q.small_ok.mean()) / gain * (high - low)
    room = min(COST_LIMIT, random_catches_up) - cost
    return float(room) if room > 0 else float("nan")

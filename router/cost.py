"""Cost of each question per model, and of a routing decision, with price sensitivity."""

import numpy as np
import pandas as pd

PRE = "pre-router"
CASCADE = "cascade"
COST_MODELS = ["real", "2x", "5x", "10x", "gpu"]


def token_cost(frame: pd.DataFrame, model: str, input_per_m: float, output_per_m: float) -> np.ndarray:
    """Dollar cost of one model's call on each question."""
    return (frame[f"{model}_prompt_tokens"] * input_per_m
            + frame[f"{model}_completion_tokens"] * output_per_m).to_numpy() / 1e6


def raw_costs(frame: pd.DataFrame, cost_model: str, prices: dict,
              latency: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (small, large) cost per question, in dollars or in GPU seconds."""
    if cost_model == "gpu":
        # The benchmark only reports per-dataset medians, so each question gets its dataset's.
        return tuple(np.array([latency.loc[(model, d), "median_s"] for d in frame["dataset"]])
                     for model in ("small", "large"))
    small, large = prices["small"], prices["large"]
    if cost_model != "real":
        ratio = float(cost_model.rstrip("x"))
        large = {key: ratio * small[key] for key in ("input_per_m", "output_per_m")}
    return (token_cost(frame, "small", small["input_per_m"], small["output_per_m"]),
            token_cost(frame, "large", large["input_per_m"], large["output_per_m"]))


def normalised_costs(frame: pd.DataFrame, cost_model: str, prices: dict,
                     latency: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale costs so always-large averages 1.00; also return the scale used."""
    small, large = raw_costs(frame, cost_model, prices, latency)
    scale = large.mean()
    return small / scale, large / scale, scale


def routed_cost(small: np.ndarray, large: np.ndarray, to_small: np.ndarray, mode: str,
                overhead: np.ndarray | float = 0.0) -> float:
    """Average cost per question of a routing decision."""
    if mode == CASCADE:
        # A cascade has already paid for the small model before it can decide.
        cost = small + np.where(to_small, 0.0, large)
    else:
        cost = np.where(to_small, small, large)
    return float(np.mean(cost + overhead))


def overhead_cost(cost_model: str, tokens: np.ndarray, cpu_seconds: float,
                  uses_embeddings: bool, prices: dict, scale: float) -> np.ndarray:
    """Router cost per question, in the same normalised units as the model costs."""
    if cost_model == "gpu":
        # Router CPU seconds counted as compute seconds; a rough but conservative exchange.
        return np.full(len(tokens), cpu_seconds / scale)
    if not uses_embeddings or "router_embedding" not in prices:
        return np.zeros(len(tokens))
    return tokens * prices["router_embedding"]["input_per_m"] / 1e6 / scale

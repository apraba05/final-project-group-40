"""Measure what the router itself costs per query, on the CPU at batch size 1."""

import platform
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from router.features import (CONFIDENCE_COLUMNS, FEATURE_SETS, QUESTION_COLUMNS, embedding_text,
                             length_row, load_encoder, text_row)
from router.models import predict

WARMUP = 20
QUERIES = 200
NEGLIGIBLE_MS = 1.0


def cpu_name() -> str:
    """The processor's marketing name, where the operating system exposes it."""
    if platform.system() == "Windows":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def milliseconds(action: Callable[[], object]) -> tuple[float, object]:
    """Run a function once and return how long it took, with its result."""
    start = time.perf_counter()
    result = action()
    return (time.perf_counter() - start) * 1000, result


def time_query(row: dict, encoder: object, models: dict) -> dict[tuple[str, str], dict]:
    """Time every router variant on one question, step by step."""
    block_ms, blocks = {}, {}
    block_ms["text"], blocks["text"] = milliseconds(lambda: list(text_row(row).values()))
    block_ms["lengths"], blocks["lengths"] = milliseconds(
        lambda: list(length_row(row["question"]).values()))
    block_ms["embeddings"], blocks["embeddings"] = milliseconds(
        lambda: encoder.encode([embedding_text(row)], show_progress_bar=False)[0])
    block_ms["confidence"], blocks["confidence"] = milliseconds(
        lambda: [float(row[c]) for c in CONFIDENCE_COLUMNS])

    timings = {}
    for (feature_set, name), model in models.items():
        used = FEATURE_SETS[feature_set]
        join_ms, x = milliseconds(lambda: np.nan_to_num(
            np.concatenate([np.asarray(blocks[b], dtype=float) for b in used]))[None, :])
        predict_ms, _ = milliseconds(lambda: predict(model, x))
        features_ms = join_ms + sum(block_ms[b] for b in used if b != "embeddings")
        embed_ms = block_ms["embeddings"] if "embeddings" in used else 0.0
        timings[feature_set, name] = {"features_ms": features_ms, "embedding_ms": embed_ms,
                                      "predict_ms": predict_ms,
                                      "total_ms": features_ms + embed_ms + predict_ms}
    return timings


def measure_overhead(frame: pd.DataFrame, models: dict, queries: int = QUERIES,
                     warmup: int = WARMUP) -> pd.DataFrame:
    """Median and p95 overhead for each (feature set, model), after a warm-up."""
    columns = QUESTION_COLUMNS + CONFIDENCE_COLUMNS
    sample = frame[columns].sample(warmup + queries, replace=len(frame) < warmup + queries,
                                   random_state=42).to_dict("records")
    encoder = load_encoder()
    for row in sample[:warmup]:
        time_query(row, encoder, models)
    records = [{"feature_set": key[0], "model": key[1], **values}
               for row in sample[warmup:]
               for key, values in time_query(row, encoder, models).items()]
    timings = pd.DataFrame(records).groupby(["feature_set", "model"], sort=False)
    summary = timings.median().add_prefix("median_")
    summary["p95_total_ms"] = timings["total_ms"].quantile(0.95)
    summary["classifier_negligible"] = summary["median_predict_ms"] < NEGLIGIBLE_MS
    return summary.reset_index()


def load_or_measure_overhead(path: Path, frame: pd.DataFrame, models: dict,
                             measure: Callable = measure_overhead) -> tuple[pd.DataFrame, str]:
    """The saved overhead table and the CPU it was timed on, timing the routers only if unsaved."""
    # GPU-time costs include these milliseconds, so timing again would change the results.
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        measure(frame, models).assign(cpu=cpu_name()).to_csv(path, index=False, lineterminator="\n")
    saved = pd.read_csv(path)
    missing = set(models) - set(zip(saved["feature_set"], saved["model"]))
    if missing:
        raise ValueError(f"{path} has no timing for {sorted(missing)}; delete it to time again")
    return saved.drop(columns="cpu"), str(saved["cpu"].iloc[0])


def expected_latency_ms(frame: pd.DataFrame, to_small: np.ndarray, mode_is_cascade: bool,
                        overhead_ms: float, latency: pd.DataFrame) -> tuple[float, float]:
    """Mean end-to-end latency (router, always-large) using per-dataset median model latency."""
    small, large = (np.array([latency.loc[(m, d), "median_s"] for d in frame["dataset"]]) * 1000
                    for m in ("small", "large"))
    if mode_is_cascade:
        models = small + np.where(to_small, 0.0, large)
    else:
        models = np.where(to_small, small, large)
    return float(overhead_ms + models.mean()), float(large.mean())

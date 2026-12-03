"""Report figures, saved as PNG and PDF."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from router.routing import (ACCURACY_SHARE, COST_LIMIT, Questions, baselines, oracle_curve,
                            random_expected, random_interval)

COST_LABEL = "Mean cost per question (always-large = 1.00)"


def save(figure: plt.Figure, directory: Path, name: str) -> None:
    """Write one figure as a 150 dpi PNG and a PDF."""
    directory.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{suffix}", dpi=150)
    plt.close(figure)


def draw_curves(axis: plt.Axes, q: Questions, routers: dict[str, pd.DataFrame]) -> None:
    """Router curves against random, the oracle, both fixed models and the target lines."""
    low = q.small_cost.mean()
    grid = np.linspace(low, 1.0, 40)
    axis.plot(grid, 100 * random_expected(q, grid), color="grey", label="random (mean, 95% interval)")
    band = np.array([random_interval(q, c) for c in grid])
    axis.fill_between(grid, 100 * band[:, 0], 100 * band[:, 1], color="grey", alpha=0.2)
    cost, accuracy = oracle_curve(q)
    axis.plot(np.append(cost, 1.0), 100 * np.append(accuracy, accuracy[-1]), color="black",
              linestyle=":", label="oracle (pre-router)")
    for label, points in routers.items():
        style = "--" if label.endswith("net") else "-"
        ordered = points.sort_values("cost")
        axis.plot(ordered["cost"], 100 * ordered["accuracy"], style, label=label)
    fixed = baselines(q)
    for name, marker in (("always_small", "s"), ("always_large", "D")):
        axis.plot(fixed[name][1], 100 * fixed[name][0], marker, color="black",
                  label=name.replace("_", "-"))
    axis.axhline(100 * ACCURACY_SHARE * q.large_ok.mean(), color="red", linewidth=0.7)
    axis.axvline(COST_LIMIT, color="red", linewidth=0.7, label="success limits")
    axis.set_xlabel(COST_LABEL)
    axis.set_ylabel("Accuracy (%)")


def accuracy_cost(q: Questions, routers: dict, title: str, directory: Path, name: str) -> None:
    """One accuracy-versus-cost figure."""
    figure, axis = plt.subplots(figsize=(8, 5.5))
    draw_curves(axis, q, routers)
    axis.set_title(title)
    axis.legend(fontsize=7)
    save(figure, directory, name)


def price_panel(panels: dict[str, tuple[Questions, dict]], directory: Path) -> None:
    """The same routers under each cost model."""
    figure, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), squeeze=False)
    for axis, (title, (q, routers)) in zip(axes[0], panels.items()):
        draw_curves(axis, q, routers)
        axis.set_title(f"cost model: {title}")
    axes[0][0].legend(fontsize=6)
    save(figure, directory, "price_sensitivity")


def ablation_bars(ablation: pd.DataFrame, directory: Path) -> None:
    """AUROC beside the normalised area, for every feature set and model."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = [("auroc", "AUROC of P(small correct) (0.5 = chance)", 0.5),
              ("area", "Area (0 = random, 1 = oracle)", 0.0)]
    for axis, (column, label, reference) in zip(axes, panels):
        table = ablation.pivot(index="feature_set", columns="model", values=column)
        table.reindex(ablation["feature_set"].unique()).plot.bar(ax=axis, rot=30)
        axis.axhline(reference, color="black", linewidth=0.8)
        axis.set_xlabel("Feature set (confidence and all are cascades)")
        axis.set_ylabel(label)
        axis.legend(title="model", fontsize=8)
    figure.suptitle("Ablation on validation, real prices, gross")
    save(figure, directory, "ablation")


def calibration(tables: dict[str, pd.DataFrame], directory: Path) -> None:
    """Reliability diagram, one line per question set."""
    figure, axis = plt.subplots(figsize=(5.5, 5))
    axis.plot([0, 1], [0, 1], color="grey", linestyle=":", label="perfectly calibrated")
    for label, table in tables.items():
        axis.plot(table["predicted"], table["observed"], marker="o", label=label)
    axis.set_xlabel("Predicted P(small correct)")
    axis.set_ylabel("Observed share correct")
    axis.legend(fontsize=8)
    save(figure, directory, "calibration")

"""Train every router variant and evaluate it. Test sets are scored only with --final."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from router import figures
from router.cost import CASCADE, COST_MODELS, PRE, normalised_costs, overhead_cost
from router.data import ROOT, load_frame, load_latency, load_prices
from router.failure import errors_by_group, reliability, worst_examples
from router.features import (EMBEDDING_MODEL, FEATURE_SETS, build_embeddings, build_matrix,
                             build_text_features)
from router.models import CANDIDATES, auroc, feature_mode, fit_tuned, predict
from router.overhead import cpu_name, expected_latency_ms, load_or_measure_overhead
from router.routing import (Questions, baselines, break_even_overhead, curve, normalised_area,
                            operating_point, pick_threshold, success)
from router.splits import SEED, assign_splits, reseed_splits

REPEAT_SEEDS = range(5)
# Not named router_*.csv, so `make clean` keeps the timing that GPU-time costs depend on.
OVERHEAD_FILE = "overhead_saved.csv"
KEYS = ["feature_set", "model"]


def eval_splits(final: bool) -> list[str]:
    """The splits that may be scored: validation only, unless this is the final run."""
    return ["val", "test", "xdomain_test"] if final else ["val"]


def fit_variants(frame: pd.DataFrame, splits: pd.Series, matrices: dict, scored: list[str]) -> dict:
    """Tune every (feature set, model) on val and predict only the splits being scored."""
    truth = frame["small_correct"].to_numpy()
    train, val = (splits == "train").to_numpy(), (splits == "val").to_numpy()
    variants = {}
    for feature_set in FEATURE_SETS:
        x = matrices[feature_set]
        for name in CANDIDATES:
            model, params = fit_tuned(name, x[train], truth[train], x[val], truth[val])
            probabilities = {s: predict(model, x[(splits == s).to_numpy()]) for s in scored}
            variants[feature_set, name] = {"model": model, "params": params, "p": probabilities}
    return variants


class Context:
    """Everything about the data that stays fixed while variants are scored."""

    def __init__(self, frame: pd.DataFrame, splits: pd.Series, embeddings: pd.DataFrame,
                 prices: dict, latency: pd.DataFrame | None) -> None:
        """Keep the shared inputs together."""
        self.frame, self.splits, self.embeddings = frame, splits, embeddings
        self.prices, self.latency = prices, latency

    def subset(self, split: str) -> pd.DataFrame:
        """The questions in one split."""
        return self.frame[self.splits == split]

    def questions(self, split: str, cost_model: str) -> tuple[Questions, float]:
        """Correctness and normalised costs for one split under one cost model."""
        part = self.subset(split)
        small, large, scale = normalised_costs(part, cost_model, self.prices, self.latency)
        return Questions(part["small_correct"].to_numpy(), part["large_correct"].to_numpy(),
                         small, large), scale

    def overhead(self, split: str, cost_model: str, feature_set: str, ms: float,
                 scale: float) -> np.ndarray:
        """Router cost per question for one variant."""
        tokens = self.embeddings.loc[self.subset(split).index, "n_tokens"].to_numpy()
        return overhead_cost(cost_model, tokens, ms / 1000, "embeddings" in FEATURE_SETS[feature_set],
                             self.prices, scale)


def score_variant(context: Context, key: tuple, variant: dict, cost_model: str,
                  ms: float, scored: list[str]) -> list[dict]:
    """Pick the threshold on val, then report gross and net results on each scored split."""
    feature_set, name = key
    mode = feature_mode(feature_set)
    q_val, _ = context.questions("val", cost_model)
    threshold = pick_threshold(curve(q_val, variant["p"]["val"], mode), q_val.large_ok.mean())
    rows = []
    for split in scored:
        q, scale = context.questions(split, cost_model)
        p = variant["p"][split]
        net = context.overhead(split, cost_model, feature_set, ms, scale)
        for kind, extra in (("gross", 0.0), ("net", net)):
            point = operating_point(q, p, threshold, mode, extra)
            room = break_even_overhead(q, point) if kind == "gross" else np.nan
            rows.append({
                "feature_set": feature_set, "model": name, "mode": mode, "cost_model": cost_model,
                "split": split, "kind": kind, **point, **success(q, point),
                "area": normalised_area(q, curve(q, p, mode, extra)),
                "overhead_cost": float(np.mean(extra)),
                "break_even_cost": room,
                "break_even_ms": room * scale * 1000 if cost_model == "gpu" else np.nan,
            })
    return rows


def predictor_table(context: Context, variants: dict, scored: list[str]) -> pd.DataFrame:
    """AUROC and Brier score of P(small correct)."""
    rows = []
    for (feature_set, name), variant in variants.items():
        for split in scored:
            truth = context.subset(split)["small_correct"].to_numpy()
            p = variant["p"][split]
            rows.append({"feature_set": feature_set, "model": name, "split": split,
                         "auroc": auroc(truth, p), "brier": float(np.mean((p - truth) ** 2)),
                         "params": json.dumps(variant["params"])})
    return pd.DataFrame(rows)


def ablation_table(points: pd.DataFrame, predictors: pd.DataFrame) -> pd.DataFrame:
    """Validation results at real prices, gross and net side by side."""
    real = points[(points["split"] == "val") & (points["cost_model"] == "real")]
    columns = KEYS + ["mode", "accuracy", "cost", "share_small", "area", "gain_over_random",
                      "above_random_interval", "passes_vs_mean", "passes"]
    gross = real[real["kind"] == "gross"][columns]
    net = real[real["kind"] == "net"][KEYS + ["cost", "area", "passes"]]
    table = gross.merge(net, on=KEYS, suffixes=("", "_net"))
    scores = predictors[predictors["split"] == "val"][KEYS + ["auroc", "brier"]]
    return scores.merge(table, on=KEYS)


def main_variants(ablation: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """The best pre-router and the best cascade by validation area."""
    best = {}
    for mode in (PRE, CASCADE):
        row = ablation[ablation["mode"] == mode].sort_values("area", ascending=False).iloc[0]
        best[mode] = (row["feature_set"], row["model"])
    return best


def repeat_seeds(context: Context, matrices: dict, scored: list[str]) -> pd.DataFrame:
    """Mean and standard deviation over split seeds, retuning for each one."""
    rows = []
    for seed in REPEAT_SEEDS:
        seeded = Context(context.frame, reseed_splits(context.frame, seed), context.embeddings,
                         context.prices, context.latency)
        variants = fit_variants(seeded.frame, seeded.splits, matrices, scored)
        for key, variant in variants.items():
            for row in score_variant(seeded, key, variant, "real", 0.0, scored):
                if row["kind"] == "gross":
                    truth = seeded.subset(row["split"])["small_correct"].to_numpy()
                    rows.append({**row, "seed": seed, "auroc": auroc(truth, variant["p"][row["split"]])})
    grouped = pd.DataFrame(rows).groupby(KEYS + ["mode", "split"], sort=False)
    stats = grouped[["auroc", "accuracy", "cost", "share_small", "area", "gain_over_random"]]
    table = stats.agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    return table.reset_index()


def router_curves(context: Context, variants: dict, best: dict, split: str,
                  cost_model: str, overhead_ms: dict) -> tuple[Questions, dict]:
    """Gross and net curves of the two main routers on one split."""
    q, scale = context.questions(split, cost_model)
    routers = {}
    for mode, key in best.items():
        label = f"{mode}: {key[0]} {key[1]}"
        extra = context.overhead(split, cost_model, key[0], overhead_ms[key], scale)
        routers[f"{label}, gross"] = curve(q, variants[key]["p"][split], mode)
        routers[f"{label}, net"] = curve(q, variants[key]["p"][split], mode, extra)
    return q, routers


def analyse_mains(context: Context, variants: dict, best: dict, points: pd.DataFrame,
                  overhead_ms: dict, scored: list[str], results: Path) -> tuple:
    """Latency, error breakdowns, calibration and examples for the two main routers."""
    latency_rows, error_tables, calibrations, examples = [], [], {}, ["# Failure examples", ""]
    for mode, key in best.items():
        for split in scored:
            part, p = context.subset(split), variants[key]["p"][split]
            chosen = points[(points["feature_set"] == key[0]) & (points["model"] == key[1])
                            & (points["split"] == split) & (points["cost_model"] == "real")]
            to_small = p >= chosen.iloc[0]["threshold"]
            if context.latency is not None:
                routed_ms, large_ms = expected_latency_ms(part, to_small, mode == CASCADE,
                                                          overhead_ms[key], context.latency)
                latency_rows.append({"mode": mode, "feature_set": key[0], "model": key[1],
                                     "split": split, "router_overhead_ms": overhead_ms[key],
                                     "end_to_end_ms": routed_ms, "always_large_ms": large_ms})
            error_tables.append(errors_by_group(part, to_small).assign(mode=mode, split=split))
            calibrations[f"{mode}, {split}"] = reliability(p, part["small_correct"].to_numpy())
            examples += [f"## {mode} ({key[0]}, {key[1]}) on {split}", "",
                         worst_examples(part, p, to_small)]
    pd.concat(error_tables).to_csv(results / "errors_by_group.csv", index=False)
    pd.concat(t.assign(series=n) for n, t in calibrations.items()).to_csv(
        results / "calibration.csv", index=False)
    (results / "failure_examples.md").write_text("\n".join(examples), encoding="utf-8")
    return pd.DataFrame(latency_rows), calibrations


def make_figures(context: Context, variants: dict, best: dict, ablation: pd.DataFrame,
                 calibrations: dict, overhead_ms: dict, scored: list[str], directory: Path) -> None:
    """Draw every report figure for the splits that were scored."""
    main_split = "test" if "test" in scored else "val"
    q, routers = router_curves(context, variants, best, main_split, "real", overhead_ms)
    figures.accuracy_cost(q, routers, f"Accuracy vs cost ({main_split}, real prices)",
                          directory, "accuracy_cost")
    cost_models = [c for c in COST_MODELS if c != "gpu" or context.latency is not None]
    figures.price_panel({c: router_curves(context, variants, best, main_split, c, overhead_ms)
                         for c in cost_models}, directory)
    figures.ablation_bars(ablation, directory)
    figures.calibration(calibrations, directory)
    if "xdomain_test" in scored:
        q, routers = router_curves(context, variants, best, "xdomain_test", "real", overhead_ms)
        figures.accuracy_cost(q, routers, "Cross-domain: CommonsenseQA", directory, "cross_domain")


def markdown_table(table: pd.DataFrame) -> str:
    """A small Markdown table with three decimals."""
    def show(value: object) -> str:
        """Format one cell."""
        return f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(show(v) for v in row) + " |"
              for row in table.itertuples(index=False)]
    return "\n".join(lines)


def pass_matrix(points: pd.DataFrame, split: str) -> pd.DataFrame:
    """Pass or fail for every model under every cost model, gross and net, on one split."""
    part = points[points["split"] == split]
    column = part["cost_model"] + " " + part["kind"]
    verdict = part["passes"].map({True: "pass", False: "fail"})
    table = part.assign(column=column, verdict=verdict).pivot(index=KEYS, columns="column",
                                                             values="verdict")
    return table[list(column.unique())].reset_index()


def cross_domain_gap(points: pd.DataFrame) -> pd.DataFrame:
    """Router-versus-random advantage in domain and cross domain; empty before the final run."""
    part = points[points["split"].isin(["test", "xdomain_test"]) & (points["cost_model"] == "real")
                  & (points["kind"] == "gross")]
    if part.empty:
        return part
    table = part.pivot(index=KEYS, columns="split", values=["gain_over_random", "area"])
    table.columns = [f"{metric} {split}" for metric, split in table.columns]
    return table.reset_index()


def write_summary(context: Context, tables: dict, best: dict, scored: list[str], path: Path) -> None:
    """results/summary.md: the key numbers, gross against net, and pass/fail."""
    fixed = []
    for split in scored:
        q, _ = context.questions(split, "real")
        fixed += [{"split": split, "baseline": n, "accuracy": a, "cost": c}
                  for n, (a, c) in baselines(q).items()]
    points = tables["points"]
    is_main = pd.Series(list(zip(points["feature_set"], points["model"]))).isin(best.values()).to_numpy()
    main = points[is_main]
    shown = ["feature_set", "model", "mode", "cost_model", "split", "kind", "accuracy", "cost",
             "share_small", "gain_over_random", "above_random_interval", "passes_vs_mean", "passes",
             "break_even_cost", "break_even_ms"]
    splits_summary = context.frame.groupby(["dataset", context.splits])["small_correct"].agg(
        ["size", "mean"]).reset_index()
    sections = [
        ("Splits (n and small-model accuracy)", splits_summary),
        ("Baselines at real prices", pd.DataFrame(fixed)),
        ("Validation ablation at real prices (gross and net)", tables["ablation"]),
        ("Main routers: every cost model, gross and net", main[shown]),
        ("Router overhead on CPU, batch size 1 (ms)", tables["overhead"]),
        ("Expected end-to-end latency (ms per question)", tables["latency"]),
        ("Mean and std over split seeds 0-4 (real prices, gross)", tables["seeds"]),
    ]
    status = "FINAL run: test sets scored." if "test" in scored else \
        "Validation only. Test and cross-domain sets have not been scored."
    notes = [
        "# Router results", "", status, "",
        f"- Embeddings: {EMBEDDING_MODEL}. Its cost uses the `router_embedding` price in "
        "config/prices.yaml (a different model) as a stand-in.",
        "- MiniLM reads at most 256 tokens; longer inputs (about 8% of MMLU) are cut off, "
        "which can drop their answer options from the embedding.",
        "- GPU cost and latency use per-dataset median latencies; per-query times are not available.",
        f"- Router overhead is timed once and then read from results/{OVERHEAD_FILE}, so GPU-time "
        "costs repeat exactly; delete that file to time again.",
        "- Split seeds 0-4 reshuffle train and val only; the main test set stays fixed.",
        "- The 2x price ratio equals the real prices.",
        "- `passes` needs 90% of large accuracy, cost <= 0.60 and accuracy above random's 95% "
        "interval; `passes_vs_mean` only asks to beat random's mean.",
        "- The classifier counts as negligible only when its median predict time is under 1 ms "
        "(`classifier_negligible` in the overhead table). Unpriced time is not free.",
        "- Break-even is blank unless the point passes; blank `break_even_ms` means no router "
        "passes under GPU cost.",
        "- Cascade areas are measured against pre-router random and oracle, so they mostly show "
        "the price of calling the small model every time; read them next to AUROC.",
        "- CPU time has no price: for non-embedding feature sets the router overhead is reported "
        "in ms and adds nothing to price-based costs (the gpu cost model counts it).",
        "- A threshold picked on val sits at the accuracy limit, so pass/fail can flip on new data.",
        "",
    ]
    sections += [(f"Pass or fail per model and price ratio ({s})", pass_matrix(points, s))
                 for s in scored]
    gap = cross_domain_gap(points)
    if len(gap):
        sections.append(("Cross-domain gap (real prices, gross)", gap))
    for title, table in sections:
        notes += [f"## {title}", "", markdown_table(table) if len(table) else "not available", ""]
    path.write_text("\n".join(notes), encoding="utf-8")


def run_info(final: bool, labels: Path, overhead_cpu: str) -> dict:
    """Versions, seeds and hardware, for reproducibility."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    packages = ["numpy", "pandas", "scikit-learn", "sentence-transformers", "torch", "matplotlib"]
    return {"final": final, "labels": labels.name, "git_commit": commit or None,
            "cpu": cpu_name(), "overhead_cpu": overhead_cpu,
            "os": platform.platform(), "python": platform.python_version(),
            "versions": {p: version(p) for p in packages}, "split_seed": SEED,
            "repeat_seeds": list(REPEAT_SEEDS), "embedding_model": EMBEDDING_MODEL}


def run(labels: Path, results: Path, figure_dir: Path, final: bool) -> None:
    """The whole pipeline: features, training, scoring, overhead, analysis and outputs."""
    results.mkdir(parents=True, exist_ok=True)
    frame = load_frame(labels)
    splits, scored = assign_splits(frame), eval_splits(final)
    embeddings = build_embeddings(frame)
    context = Context(frame, splits, embeddings, load_prices(), load_latency())
    text = build_text_features(frame)
    matrices = {name: build_matrix(frame, embeddings, name, text) for name in FEATURE_SETS}
    variants = fit_variants(frame, splits, matrices, scored)

    overhead, overhead_cpu = load_or_measure_overhead(
        results / OVERHEAD_FILE, context.subset("val"), {k: v["model"] for k, v in variants.items()})
    overhead_ms = {(r.feature_set, r.model): r.median_total_ms for r in overhead.itertuples()}
    cost_models = [c for c in COST_MODELS if c != "gpu" or context.latency is not None]
    points = pd.DataFrame([row for key, variant in variants.items() for c in cost_models
                           for row in score_variant(context, key, variant, c, overhead_ms[key], scored)])
    predictors = predictor_table(context, variants, scored)
    ablation = ablation_table(points, predictors)
    best = main_variants(ablation)
    latency, calibrations = analyse_mains(context, variants, best, points, overhead_ms, scored, results)
    seeds = repeat_seeds(context, matrices, scored)

    tables = {"points": points, "ablation": ablation, "overhead": overhead,
              "latency": latency, "seeds": seeds}
    for name, table in {**tables, "predictors": predictors}.items():
        table.to_csv(results / f"router_{name}.csv", index=False)
    make_figures(context, variants, best, ablation, calibrations, overhead_ms, scored, figure_dir)
    write_summary(context, tables, best, scored, results / "summary.md")
    (results / "run_info.json").write_text(
        json.dumps(run_info(final, labels, overhead_cpu), indent=2), encoding="utf-8")
    print((results / "summary.md").read_text(encoding="utf-8").split("## Main routers")[0])
    print(f"main routers: {best}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "labels")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--final", action="store_true",
                        help="score the test sets; only after both of us agree to freeze")
    args = parser.parse_args()
    run(args.labels, args.results, args.figures, args.final)


if __name__ == "__main__":
    main()

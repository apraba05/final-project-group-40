"""Cost normalisation, leakage, splits and baselines on tiny hand-made examples."""

import numpy as np
import pandas as pd
import pytest

from router.cost import CASCADE, PRE, normalised_costs, routed_cost
from router.features import (CATEGORY_OF, build_matrix, build_text_features, check_no_leakage,
                             text_row)
from router.overhead import expected_latency_ms, load_or_measure_overhead
from router.routing import (Questions, baselines, break_even_overhead, curve, normalised_area,
                            operating_point, pick_threshold, random_expected, random_interval,
                            success)
from router.run import eval_splits
from router.splits import assign_splits, reseed_splits

PRICES = {"small": {"input_per_m": 1.0, "output_per_m": 1.0},
          "large": {"input_per_m": 2.0, "output_per_m": 2.0}}
# Four questions: both right, only large right, only small right, neither.
TINY = Questions(small_ok=np.array([1, 0, 1, 0]), large_ok=np.array([1, 1, 0, 0]),
                 small_cost=np.full(4, 0.5), large_cost=np.full(4, 1.0))


def token_frame() -> pd.DataFrame:
    """Two questions with known token counts."""
    return pd.DataFrame({f"{m}_{t}_tokens": [10, 30] for m in ("small", "large")
                         for t in ("prompt", "completion")})


@pytest.mark.parametrize("cost_model, small_mean", [("real", 0.5), ("5x", 0.2), ("10x", 0.1)])
def test_always_large_costs_one(cost_model: str, small_mean: float) -> None:
    """Costs are scaled so always-large averages 1.00 and the ratio holds."""
    small, large, _ = normalised_costs(token_frame(), cost_model, PRICES)
    assert large.mean() == pytest.approx(1.0)
    assert small.mean() == pytest.approx(small_mean)


def test_pre_router_pays_one_model() -> None:
    """A pre-router pays only for the model it picks."""
    to_small = np.array([True, True, False, False])
    assert routed_cost(TINY.small_cost, TINY.large_cost, to_small, PRE) == pytest.approx(0.75)


def test_cascade_always_pays_small() -> None:
    """A cascade pays for the small model on every question."""
    to_small = np.array([True, True, False, False])
    assert routed_cost(TINY.small_cost, TINY.large_cost, to_small, CASCADE) == pytest.approx(1.0)
    assert routed_cost(TINY.small_cost, TINY.large_cost, to_small, CASCADE, 0.1) == pytest.approx(1.1)


@pytest.mark.parametrize("column", ["small_correct", "small_parsed", "large_avg_logprob", "gold"])
def test_leakage_assert(column: str) -> None:
    """Columns that reveal the answer are rejected."""
    with pytest.raises(AssertionError):
        check_no_leakage(["small_avg_logprob", column])


def test_text_features_cover_mmlu_subjects() -> None:
    """All 57 subjects have a category and a row records it."""
    assert len(CATEGORY_OF) == 57
    assert CATEGORY_OF["anatomy"] == "other"  # health subject in the source grouping
    row = text_row({"question": "Is 2 + 2 = 4?", "choices": ["a", "b"], "dataset": "mmlu",
                    "subject": "virology"})
    assert (row["category_other"], row["dataset_mmlu"], row["n_choices"]) == (1.0, 1.0, 2)
    assert row["number_count"] == 3


def test_baselines() -> None:
    """Hand-computed accuracy and cost of the fixed baselines."""
    result = baselines(TINY)
    assert result["always_small"] == (0.5, 0.5)
    assert result["always_large"] == (0.5, 1.0)
    # Only the one question large rescues is worth paying for.
    assert result["oracle"] == (0.75, 0.625)


def test_random_baseline() -> None:
    """Random routing interpolates between the two models and skips tiny intervals."""
    q = Questions(np.zeros(100), np.ones(100), np.full(100, 0.5), np.ones(100))
    assert random_expected(q, 0.75) == pytest.approx(0.5)
    low, high = random_interval(q, 0.75, draws=50)
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)
    assert np.isnan(random_interval(TINY, 0.75)).all()


def test_threshold_and_perfect_router() -> None:
    """A router that ranks rescues correctly matches the oracle."""
    q = Questions(np.array([1, 1, 0, 0]), np.ones(4), np.full(4, 0.5), np.ones(4))
    p = np.array([0.9, 0.8, 0.2, 0.1])
    points = curve(q, p, PRE)
    threshold = pick_threshold(points, 1.0)
    point = operating_point(q, p, threshold, PRE)
    assert (point["accuracy"], point["cost"]) == (1.0, 0.75)
    assert normalised_area(q, points) == pytest.approx(1.0, abs=0.01)
    assert np.isnan(break_even_overhead(q, point))  # already above the 0.60 cost limit


def test_random_interval_does_not_depend_on_the_seed() -> None:
    """The verdict must not change with the random seed."""
    q = Questions(np.repeat([1, 1, 0, 0], 150), np.repeat([1, 0, 1, 0], [250, 150, 150, 50]),
                  np.full(600, 0.5), np.ones(600))
    assert len({random_interval(q, 0.6, seed=seed) for seed in range(5)}) == 1


def test_beating_random_needs_the_interval() -> None:
    """A point barely above random's mean beats the mean but does not pass."""
    q = Questions(np.repeat([1, 0], [180, 20]), np.ones(200), np.full(200, 0.5), np.ones(200))
    # Random routing at cost 0.55 averages 0.91 accuracy here.
    result = success(q, {"accuracy": 0.912, "cost": 0.55})
    assert result["passes_vs_mean"] and not result["passes"]


def test_latency_counts_overhead_and_cascade_calls() -> None:
    """End-to-end time adds the router to the chosen model, and a cascade also runs small."""
    frame = pd.DataFrame({"dataset": ["gsm8k", "gsm8k"]})
    latency = pd.DataFrame({"median_s": [1.0, 3.0]}, index=pd.MultiIndex.from_tuples(
        [("small", "gsm8k"), ("large", "gsm8k")]))
    to_small = np.array([True, False])
    assert expected_latency_ms(frame, to_small, False, 10.0, latency) == (2010.0, 3000.0)
    assert expected_latency_ms(frame, to_small, True, 10.0, latency) == (2510.0, 3000.0)


def toy_frame() -> pd.DataFrame:
    """A frame with all three datasets and one repeated question."""
    n = 300
    dataset = np.repeat(["gsm8k", "mmlu", "commonsense_qa"], 100)
    frame = pd.DataFrame({"dataset": dataset, "small_correct": np.tile([0, 1], n // 2),
                          "question": [f"q{i}" for i in range(n)]})
    frame.loc[2, "question"] = "q0"
    return frame


def test_splits() -> None:
    """Fractions hold, CommonsenseQA is cross-domain and repeats stay together."""
    frame = toy_frame()
    splits = assign_splits(frame)
    assert set(splits[frame["dataset"] == "commonsense_qa"]) == {"xdomain_test"}
    counts = splits.value_counts()
    assert abs(counts["train"] - 120) <= 3 and abs(counts["test"] - 40) <= 3
    assert splits[0] == splits[2]


def test_reseeding_keeps_test_locked() -> None:
    """Other seeds only move questions between train and val."""
    frame = toy_frame()
    base, other = assign_splits(frame), reseed_splits(frame, 1)
    assert ((base == "test") == (other == "test")).all()
    assert (base != other).any()


def fake_overhead(ms: float, calls: list) -> object:
    """Stand in for the timing run, which needs the embedding model and varies by machine."""
    def measure(frame: pd.DataFrame, models: dict) -> pd.DataFrame:
        calls.append(ms)
        return pd.DataFrame([{"feature_set": f, "model": m, "median_total_ms": ms}
                             for f, m in models])
    return measure


def test_saved_overhead_is_reused(tmp_path) -> None:
    """Overhead is timed once; later runs cost from the saved file."""
    path, calls = tmp_path / "overhead.csv", []
    models = {("text", "tree"): None}
    first, cpu = load_or_measure_overhead(path, None, models, fake_overhead(1.5, calls))
    again, saved_cpu = load_or_measure_overhead(path, None, models, fake_overhead(9.0, calls))
    assert calls == [1.5]
    assert list(first["median_total_ms"]) == list(again["median_total_ms"]) == [1.5]
    assert cpu == saved_cpu and "cpu" not in again.columns


def test_saved_overhead_must_cover_every_router(tmp_path) -> None:
    """A saved file that lacks a variant is an error, not a silent re-timing."""
    path = tmp_path / "overhead.csv"
    load_or_measure_overhead(path, None, {("text", "tree"): None}, fake_overhead(1.0, []))
    both = {("text", "tree"): None, ("text", "logreg"): None}
    with pytest.raises(ValueError, match="delete"):
        load_or_measure_overhead(path, None, both, fake_overhead(1.0, []))


def question_frame() -> pd.DataFrame:
    """Two questions, indexed by qid."""
    return pd.DataFrame({"dataset": ["gsm8k", "mmlu"], "subject": [None, "virology"],
                         "question": ["What is 2 + 3?", "Which is a virus?"],
                         "choices": [None, ["a", "b"]]}, index=pd.Index(["a1", "b2"], name="qid"))


def test_text_features_are_cached_by_qid(tmp_path) -> None:
    """Cached rows are read back and only unseen qids are computed."""
    path, frame = tmp_path / "text.parquet", question_frame()
    build_text_features(frame.iloc[:1], path)
    cached = pd.read_parquet(path)
    cached.loc["a1", "char_len"] = -1  # marks the row as coming from the cache
    cached.to_parquet(path)
    table = build_text_features(frame, path)
    assert list(table["char_len"]) == [-1, len("Which is a virus?")]
    assert list(table.columns) == list(text_row(frame.iloc[0].to_dict()))


def test_text_cache_from_other_code_is_rebuilt(tmp_path) -> None:
    """A cache written by a different feature definition is not trusted."""
    path, frame = tmp_path / "text.parquet", question_frame()
    build_text_features(frame, path)
    pd.read_parquet(path).assign(version="old", char_len=-1).to_parquet(path)
    assert (build_text_features(frame, path)["char_len"] > 0).all()


@pytest.mark.parametrize("name", ["text", "text_no_dataset"])
def test_cached_features_build_the_same_matrix(tmp_path, name: str) -> None:
    """Using the cache changes nothing the models see."""
    frame = question_frame()
    cached = build_text_features(frame, tmp_path / "text.parquet")
    assert np.array_equal(build_matrix(frame, None, name, cached), build_matrix(frame, None, name))


def test_test_sets_need_final() -> None:
    """Without --final only validation is scored."""
    assert eval_splits(False) == ["val"]
    assert "test" in eval_splits(True)


def test_escalation_value() -> None:
    """Moving a dataset to the large model counts answers gained and lost, and its extra cost."""
    from router.analysis import escalation_value

    frame = token_frame().assign(dataset=["gsm8k", "mmlu"], small_correct=[0, 1],
                                 large_correct=[1, 0])
    table = escalation_value(frame, PRICES).set_index("dataset")
    assert table.loc["gsm8k", ["gained", "lost"]].tolist() == [1, 0]
    assert table.loc["mmlu", ["gained", "lost"]].tolist() == [0, 1]
    # After scaling, small costs 0.25 and 0.75 and large 0.5 and 1.5; the extra is spread over both.
    assert table.loc["gsm8k", "extra_cost"] == pytest.approx(0.125)

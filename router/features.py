"""Build router features: question text, MiniLM embeddings and small-model confidence."""

import argparse
import hashlib
import inspect
import re
from pathlib import Path

import numpy as np
import pandas as pd

from labelling.prompts import format_choices
from router.data import ROOT

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.parquet"
TEXT_PATH = ROOT / "data" / "text_features.parquet"
QUESTION_COLUMNS = ["dataset", "subject", "question", "choices"]
CONFIDENCE_COLUMNS = ["small_avg_logprob", "small_min_logprob",
                      "small_completion_tokens", "small_parse_ok"]
DATASETS = ["gsm8k", "mmlu", "commonsense_qa"]

# Subject grouping from the MMLU paper's repository (hendrycks/test, categories.py).
MMLU_SUBJECTS = {
    "stem": """abstract_algebra astronomy college_biology college_chemistry
        college_computer_science college_mathematics college_physics computer_security
        conceptual_physics electrical_engineering elementary_mathematics high_school_biology
        high_school_chemistry high_school_computer_science high_school_mathematics
        high_school_physics high_school_statistics machine_learning""",
    "humanities": """formal_logic high_school_european_history high_school_us_history
        high_school_world_history international_law jurisprudence logical_fallacies
        moral_disputes moral_scenarios philosophy prehistory professional_law world_religions""",
    "social_sciences": """econometrics high_school_geography high_school_government_and_politics
        high_school_macroeconomics high_school_microeconomics high_school_psychology
        human_sexuality professional_psychology public_relations security_studies sociology
        us_foreign_policy""",
    "other": """anatomy business_ethics clinical_knowledge college_medicine global_facts human_aging
        management marketing medical_genetics miscellaneous nutrition professional_accounting
        professional_medicine virology""",
}
CATEGORY_OF = {subject: name for name, text in MMLU_SUBJECTS.items() for subject in text.split()}

# Feature set name -> the blocks it is built from.
FEATURE_SETS = {
    "text": ["text"],
    "text_no_dataset": ["lengths"],
    "embeddings": ["embeddings"],
    "text+embeddings": ["text", "embeddings"],
    "confidence": ["confidence"],
    "all": ["text", "embeddings", "confidence"],
}


def check_no_leakage(columns: list[str]) -> None:
    """Fail if any column would reveal the answer or the large model's behaviour."""
    banned = [c for c in columns
              if c in ("gold", "small_correct", "small_parsed") or c.startswith("large_")]
    assert not banned, f"leaking columns used as features: {banned}"


def length_row(question: str) -> dict[str, float]:
    """Features computed from the question text alone."""
    return {
        "char_len": len(question),
        "word_len": len(question.split()),
        "digit_count": sum(ch.isdigit() for ch in question),
        "number_count": len(re.findall(r"\d+(?:[.,]\d+)*", question)),
    }


def text_row(row: dict) -> dict[str, float]:
    """Length features plus choices, dataset and MMLU category."""
    choices = row["choices"]
    features = length_row(row["question"])
    features["has_choices"] = float(choices is not None)
    features["n_choices"] = 0 if choices is None else len(choices)
    features.update({f"dataset_{name}": float(row["dataset"] == name) for name in DATASETS})
    category = CATEGORY_OF.get(row["subject"])
    features.update({f"category_{name}": float(category == name) for name in MMLU_SUBJECTS})
    return features


def embedding_text(row: dict) -> str:
    """The text that gets embedded: the question followed by its options."""
    if row["choices"] is None:
        return row["question"]
    return f"{row['question']}\n{format_choices(row['choices'])}"


def load_encoder() -> object:
    """Load the sentence-embedding model on the CPU."""
    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def build_embeddings(frame: pd.DataFrame, path: Path = EMBEDDINGS_PATH) -> pd.DataFrame:
    """Return embeddings and token counts by qid, computing only what is not cached."""
    cached = pd.read_parquet(path) if path.exists() else None
    missing = frame if cached is None else frame[~frame.index.isin(cached.index)]
    if len(missing):
        encoder = load_encoder()
        texts = [embedding_text(row) for row in missing[QUESTION_COLUMNS].to_dict("records")]
        vectors = encoder.encode(texts, batch_size=64, show_progress_bar=False)
        new = pd.DataFrame(vectors, index=missing.index,
                           columns=[f"emb_{i}" for i in range(vectors.shape[1])])
        tokens = encoder.tokenizer(texts, truncation=True, max_length=encoder.max_seq_length)
        new.insert(0, "n_tokens", [len(ids) for ids in tokens["input_ids"]])
        cached = new if cached is None else pd.concat([cached, new])
        cached.rename_axis("qid").to_parquet(path)
    return cached.loc[frame.index]


def text_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Text features for every question, indexed like the frame."""
    rows = frame[QUESTION_COLUMNS].to_dict("records")
    return pd.DataFrame([text_row(row) for row in rows], index=frame.index)


def text_version() -> str:
    """A fingerprint of the text feature definitions, to spot an outdated cache."""
    source = "".join([inspect.getsource(length_row), inspect.getsource(text_row),
                      repr(DATASETS), repr(MMLU_SUBJECTS)])
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def build_text_features(frame: pd.DataFrame, path: Path = TEXT_PATH) -> pd.DataFrame:
    """Return text features by qid, computing only what is not cached."""
    version = text_version()
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and not (cached["version"] == version).all():
        cached = None
    missing = frame if cached is None else frame[~frame.index.isin(cached.index)]
    if len(missing):
        new = text_table(missing).assign(version=version)
        cached = new if cached is None else pd.concat([cached, new])
        cached.rename_axis("qid").to_parquet(path)
    return cached.loc[frame.index].drop(columns="version")


def feature_block(frame: pd.DataFrame, embeddings: pd.DataFrame | None, block: str,
                  text: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build one block of features, reading only the columns that block is allowed."""
    if block == "confidence":
        check_no_leakage(CONFIDENCE_COLUMNS)
        # An empty output has no log-probabilities; treat it as zero confidence information.
        return frame[CONFIDENCE_COLUMNS].astype(float).fillna(0.0)
    if block == "embeddings":
        return embeddings.loc[frame.index].drop(columns="n_tokens")
    table = text_table(frame) if text is None else text.loc[frame.index]
    return table[list(length_row(""))] if block == "lengths" else table


def build_matrix(frame: pd.DataFrame, embeddings: pd.DataFrame | None, name: str,
                 text: pd.DataFrame | None = None) -> np.ndarray:
    """Stack a feature set's blocks into a numeric matrix, one row per question."""
    table = pd.concat([feature_block(frame, embeddings, b, text) for b in FEATURE_SETS[name]], axis=1)
    check_no_leakage(list(table.columns))
    return table.to_numpy(dtype=float)


def main() -> None:
    """Compute and cache the text features and embeddings for every question."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    questions = pd.read_parquet(ROOT / "data" / "questions.parquet").set_index("qid")
    text = build_text_features(questions)
    print(f"{len(text)} questions with text features -> {TEXT_PATH}")
    embeddings = build_embeddings(questions)
    print(f"{len(embeddings)} questions embedded -> {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()

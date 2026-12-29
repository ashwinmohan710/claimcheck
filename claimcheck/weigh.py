"""Read one abstract against a claim and decide: supports, refutes or says nothing."""

from functools import lru_cache

import joblib
import numpy as np

from claimcheck import corpus, models

LABELS = ["CONTRADICT", "NOINFO", "SUPPORT"]
MODEL = corpus.ROOT / "data" / "verdict.joblib"


def sentence_scores(claim: str, document: dict) -> np.ndarray:
    """One row per sentence: contradict, entail, neutral."""
    return models.nli([(sentence, claim) for sentence in document["sentences"]])


def features(scores: np.ndarray, rank: int) -> list[float]:
    contra, entail = scores[:, 0], scores[:, 1]
    # Conclusions usually come last in an abstract, so those sentences get their own columns.
    tail = scores[-3:]
    return [
        contra.max(), entail.max(), contra.mean(), entail.mean(),
        tail[:, 0].max(), tail[:, 1].max(), np.sort(contra)[-2:].mean(), np.sort(entail)[-2:].mean(),
        1.0 / (rank + 1),
    ]  # fmt: skip


def decisive(scores: np.ndarray, label: str) -> int | None:
    if label == "NOINFO":
        return None
    return int(scores[:, 0 if label == "CONTRADICT" else 1].argmax())


@lru_cache(maxsize=1)
def classifier():
    return joblib.load(MODEL)


def weigh(claim: str, ids: list[int]) -> list[dict]:
    documents = corpus.abstracts()
    out = []
    for rank, key in enumerate(ids):
        scores = sentence_scores(claim, documents[key])
        probabilities = classifier().predict_proba([features(scores, rank)])[0]
        chance = dict(zip(classifier().classes_, probabilities, strict=True))
        label = max(chance, key=chance.get)
        out.append(
            {
                **documents[key],
                "label": label,
                "supports": round(float(chance["SUPPORT"]), 3),
                "refutes": round(float(chance["CONTRADICT"]), 3),
                "sentence": decisive(scores, label),
            }
        )
    return out


def verdict(papers: list[dict]) -> tuple[str, float]:
    """Which way the scale tips, and by how much: -1 is fully refuted, 1 fully supported."""
    support = sum(p["supports"] for p in papers if p["label"] == "SUPPORT")
    refute = sum(p["refutes"] for p in papers if p["label"] == "CONTRADICT")
    if not support and not refute:
        return "NOINFO", 0.0
    return ("SUPPORT" if support >= refute else "CONTRADICT"), round(
        (support - refute) / (support + refute), 3
    )

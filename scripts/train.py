"""Train the small verdict model on SciFact's training claims and score everything on its dev claims.

python -m scripts.train
"""

import json
from collections import Counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold

from claimcheck import corpus
from claimcheck.search import MODES, search
from claimcheck.weigh import MODEL, features, sentence_scores, verdict

SHOWN = 3  # abstracts weighed per claim


CACHE = corpus.ROOT / "data" / "features.joblib"


def read(split: str) -> list[dict]:
    """Run the language model once over every claim and abstract pair we need."""
    documents = corpus.abstracts()
    out = []
    for claim in corpus.claims(split):
        found = search(claim["claim"], "both", SHOWN)
        # Training also learns from the labelled abstracts that search missed.
        missed = [d for d in claim["evidence"] if d not in found] if split == "train" else []
        rows = [
            features(sentence_scores(claim["claim"], documents[key]), min(rank, SHOWN - 1))
            for rank, key in enumerate(found + missed)
        ]
        labels = [claim["evidence"].get(key, ("NOINFO", []))[0] for key in found + missed]
        out.append({**claim, "rows": rows, "labels": labels})
    return out


def call(model, rows: list[list[float]]) -> str:
    papers = []
    for p in model.predict_proba(rows):
        chance = dict(zip(model.classes_, p, strict=True))
        label = max(chance, key=chance.get)
        papers.append({"label": label, "supports": chance["SUPPORT"], "refutes": chance["CONTRADICT"]})
    return verdict(papers)[0]


def truth(claim: dict) -> str:
    counted = Counter(label for label, _ in claim["evidence"].values()).most_common(1)
    return counted[0][0] if counted else "NOINFO"


def choose(train: list[dict]) -> LogisticRegression:
    """Pick the class weighting by five-fold cross-validation on training claims only."""
    scored = []
    for boost in (1.0, 1.5, 2.0, 3.0, 4.0):
        for c in (0.1, 1.0, 10.0):
            settings = {
                "max_iter": 4000,
                "C": c,
                "class_weight": {"NOINFO": 1, "SUPPORT": boost, "CONTRADICT": boost * 1.5},
            }
            guesses, actual = [], []
            for fit, hold in KFold(5, shuffle=True, random_state=0).split(train):
                x = [r for i in fit for r in train[i]["rows"]]
                y = [label for i in fit for label in train[i]["labels"]]
                model = LogisticRegression(**settings).fit(x, y)
                guesses += [call(model, train[i]["rows"][:SHOWN]) for i in hold]
                actual += [truth(train[i]) for i in hold]
            score = f1_score(actual, guesses, average="macro") + accuracy_score(actual, guesses)
            scored.append((score, boost, c, settings))
    best = max(scored, key=lambda s: s[0])
    print("chosen boost", best[1], "C", best[2], flush=True)
    x = [r for claim in train for r in claim["rows"]]
    y = [label for claim in train for label in claim["labels"]]
    return LogisticRegression(**best[3]).fit(x, y)


def main():
    if CACHE.exists():
        data = joblib.load(CACHE)
    else:
        data = {split: read(split) for split in ("train", "dev")}
        joblib.dump(data, CACHE)
    model = choose(data["train"])
    joblib.dump(model, MODEL)

    dev = corpus.claims("dev")
    answerable = [c for c in dev if c["evidence"]]
    retrieval = []
    for mode in MODES:
        ranked = [search(c["claim"], mode, 10) for c in answerable]
        entry = {"mode": mode}
        for k in (1, 3, 10):
            hit = [bool(set(r[:k]) & set(c["evidence"])) for r, c in zip(ranked, answerable, strict=True)]
            entry[f"top{k}"] = round(float(np.mean(hit)), 3)
        retrieval.append(entry)
        print(entry, flush=True)

    right, table = 0, Counter()
    for claim in data["dev"]:
        said = call(model, claim["rows"])
        right += said == truth(claim)
        table[truth(claim), said] += 1
    common = max(Counter(t for t, _ in table.elements()).values())
    metrics = {
        "dev_claims": len(dev),
        "answerable": len(answerable),
        "retrieval": retrieval,
        "verdict_right": right,
        "verdict_guess_most_common": common,
        "confusion": [{"truth": t, "called": c, "count": n} for (t, c), n in sorted(table.items())],
    }
    (corpus.ROOT / "data" / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(metrics["verdict_right"], "of", len(dev), "vs", common, table)


if __name__ == "__main__":
    main()

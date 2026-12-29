import json

import numpy as np

from claimcheck import corpus, weigh
from claimcheck.keywords import BM25, fuse, words


def test_words_drop_filler_and_punctuation():
    assert words("The risk of IL-6 is high.") == ["risk", "il", "6", "high"]


def test_keyword_search_prefers_rare_matching_words():
    index = BM25({1: "cells divide in culture", 2: "aspirin lowers stroke risk", 3: "cells in mice"})
    assert index.search("aspirin and stroke")[0][0] == 2
    assert index.search("zebrafish") == []


def test_fusion_rewards_agreement():
    assert fuse([1, 2, 3], [2, 4, 1])[0] == 2


def test_verdict_tips_toward_the_heavier_side():
    paper = lambda label, s, r: {"label": label, "supports": s, "refutes": r}  # noqa: E731
    assert weigh.verdict([paper("NOINFO", 0.2, 0.1)]) == ("NOINFO", 0.0)
    assert weigh.verdict([paper("SUPPORT", 0.9, 0.0)]) == ("SUPPORT", 1.0)
    call, tilt = weigh.verdict([paper("SUPPORT", 0.5, 0.1), paper("CONTRADICT", 0.1, 0.9)])
    assert call == "CONTRADICT" and -1 < tilt < 0


def test_the_highlighted_sentence_matches_the_label():
    scores = np.array([[0.1, 0.8, 0.1], [0.7, 0.1, 0.2], [0.0, 0.0, 1.0]])
    assert weigh.decisive(scores, "SUPPORT") == 0
    assert weigh.decisive(scores, "CONTRADICT") == 1
    assert weigh.decisive(scores, "NOINFO") is None
    assert len(weigh.features(scores, 0)) == 9


def test_published_results_add_up():
    m = json.loads((corpus.ROOT / "data" / "metrics.json").read_text())
    assert sum(row["count"] for row in m["confusion"]) == m["dev_claims"] == 300
    assert sum(r["count"] for r in m["confusion"] if r["truth"] == r["called"]) == m["verdict_right"]
    assert all(r["top1"] <= r["top3"] <= r["top10"] <= 1 for r in m["retrieval"])

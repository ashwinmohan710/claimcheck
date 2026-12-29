"""Plain keyword search (BM25), the baseline everything else has to beat."""

import math
import re
from collections import Counter, defaultdict

STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were with".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, documents: dict[int, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths: dict[int, int] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for key, text in documents.items():
            counts = Counter(words(text))
            self.lengths[key] = sum(counts.values())
            for word, n in counts.items():
                self.postings[word].append((key, n))
        self.average = sum(self.lengths.values()) / max(len(self.lengths), 1)

    def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self.lengths)
        for word in set(words(query)):
            found = self.postings.get(word, [])
            rarity = math.log(1 + (total - len(found) + 0.5) / (len(found) + 0.5))
            for key, n in found:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[key] / self.average)
                scores[key] += rarity * n * (self.k1 + 1) / (n + norm)
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def fuse(*rankings: list[int], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: reward documents that several searches place near the top."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, key in enumerate(ranking):
            scores[key] += 1 / (k + position + 1)
    return sorted(scores, key=lambda key: (-scores[key], key))

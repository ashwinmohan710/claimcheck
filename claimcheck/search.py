"""Keyword, meaning (LanceDB vector search) and combined search over the abstracts."""

from functools import lru_cache

import lancedb
import numpy as np

from claimcheck import corpus, models
from claimcheck.keywords import BM25, fuse

DB = corpus.ROOT / "data" / "lancedb"
MODES = ("keywords", "meaning", "both")


def build() -> None:
    documents = corpus.abstracts()
    db = lancedb.connect(DB)
    if "abstracts" in db.list_tables().tables:
        return
    # Embed in small batches and write as we go, so a laptop with little memory can finish.
    keys = list(documents)
    table = None
    for start in range(0, len(keys), 256):
        chunk = keys[start : start + 256]
        vectors = models.embedder().embed([corpus.text(documents[k]) for k in chunk], batch_size=4)
        rows = [{"id": k, "vector": v.astype(np.float32)} for k, v in zip(chunk, vectors, strict=True)]
        if table is None:
            table = db.create_table("abstracts_partial", rows, mode="overwrite")
        else:
            table.add(rows)
        print(f"embedded {start + len(chunk)} of {len(keys)}", flush=True)
    db.create_table("abstracts", table.to_arrow(), mode="overwrite")
    db.drop_table("abstracts_partial")


@lru_cache(maxsize=1)
def _vectors():
    return lancedb.connect(DB).open_table("abstracts")


@lru_cache(maxsize=1)
def _keywords() -> BM25:
    return BM25({key: corpus.text(d) for key, d in corpus.abstracts().items()})


def search(claim: str, mode: str = "both", limit: int = 6) -> list[int]:
    by_word = [key for key, _ in _keywords().search(claim, 50)]
    if mode == "keywords":
        return by_word[:limit]
    vector = next(iter(models.embedder().query_embed(claim)))
    by_meaning = [row["id"] for row in _vectors().search(vector).distance_type("cosine").limit(50).to_list()]
    if mode == "meaning":
        return by_meaning[:limit]
    return fuse(by_word, by_meaning)[:limit]

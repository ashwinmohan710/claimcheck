import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "scifact"


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (RAW / name).read_text().splitlines()]


@lru_cache(maxsize=1)
def abstracts() -> dict[int, dict]:
    return {
        d["doc_id"]: {"id": d["doc_id"], "title": d["title"], "sentences": d["abstract"]}
        for d in lines("corpus.jsonl")
    }


def text(document: dict) -> str:
    return document["title"] + " " + " ".join(document["sentences"])


def claims(split: str) -> list[dict]:
    """Each claim with its label per abstract: {doc_id: ('SUPPORT' or 'CONTRADICT', [sentence numbers])}."""
    out = []
    for c in lines(f"claims_{split}.jsonl"):
        evidence = {
            int(doc): (sets[0]["label"], sorted({s for e in sets for s in e["sentences"]}))
            for doc, sets in c.get("evidence", {}).items()
        }
        out.append({"id": c["id"], "claim": c["claim"], "evidence": evidence})
    return out

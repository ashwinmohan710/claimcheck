"""Serve the scale: check a claim, list sample claims, report how often the tool is right."""

import json
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from claimcheck import corpus
from claimcheck.search import search
from claimcheck.weigh import verdict, weigh

app = FastAPI(title="ClaimCheck")
SHOWN = 3


class Check(BaseModel):
    claim: str = Field(max_length=300)
    mode: Literal["keywords", "meaning", "both"] = "both"


@lru_cache(maxsize=1)
def _dev() -> list[dict]:
    return corpus.claims("dev")


def experts(claim: str) -> str | None:
    """What SciFact's annotators concluded, when the claim is one of their dev claims."""
    for c in _dev():
        if c["claim"] == claim:
            labels = [label for label, _ in c["evidence"].values()]
            return max(set(labels), key=labels.count) if labels else "NOINFO"
    return None


@app.post("/api/check")
def check(body: Check) -> dict:
    claim = " ".join(body.claim.split())
    if len(claim.split()) < 3:
        raise HTTPException(422, "Write the claim as a full sentence, at least three words.")
    papers = weigh(claim, search(claim, body.mode, SHOWN))
    call, tilt = verdict(papers)
    return {
        "claim": claim,
        "mode": body.mode,
        "papers": papers,
        "verdict": call,
        "tilt": tilt,
        "experts": experts(claim),
    }


@app.get("/api/examples")
def examples() -> list[str]:
    return json.loads((corpus.ROOT / "data" / "examples.json").read_text())


@app.get("/api/metrics")
def metrics() -> dict:
    return json.loads((corpus.ROOT / "data" / "metrics.json").read_text())


if (corpus.ROOT / "web" / "dist").exists():
    app.mount("/", StaticFiles(directory=corpus.ROOT / "web" / "dist", html=True))

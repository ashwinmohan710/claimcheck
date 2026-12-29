"""Fetch SciFact and the two models, then embed the abstracts into the vector database.

    python -m scripts.setup

About 100 MB of downloads and a few minutes of embedding on a laptop.
"""

import tarfile
from urllib.request import urlopen, urlretrieve

from claimcheck import corpus, models, search

SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
NLI = "https://huggingface.co/Xenova/nli-deberta-v3-xsmall/resolve/main/"


def main():
    corpus.RAW.mkdir(parents=True, exist_ok=True)
    if not (corpus.RAW / "corpus.jsonl").exists():
        with (
            urlopen(SCIFACT, timeout=120) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                if member.name.count("/") == 1 and member.name.endswith(".jsonl"):
                    member.name = member.name.split("/")[1]
                    archive.extract(member, corpus.RAW, filter="data")
    models.NLI_DIR.mkdir(parents=True, exist_ok=True)
    for path in ("tokenizer.json", "onnx/model_quantized.onnx"):
        target = models.NLI_DIR / path.split("/")[-1]
        if not target.exists():
            urlretrieve(NLI + path, target)
    search.build()
    print("ready")


if __name__ == "__main__":
    main()

# ClaimCheck

Type a biomedical claim and see it weighed on a balance scale. The app finds research abstracts about it,
reads each one sentence by sentence, and drops it onto the side it takes: supports or refutes. Click a paper
to read the abstract with the sentence that mattered highlighted.

![The scale tipping on a claim](docs/scale.png)

## How it works

1. **Search.** Keyword search (BM25, written from scratch here) and meaning search (MiniLM embeddings stored
   in LanceDB) each rank 5,183 abstracts. Their rankings are merged with reciprocal rank fusion.
2. **Read.** A small natural language inference model (DeBERTa v3 xsmall, ONNX, runs on a CPU) scores every
   sentence for whether it backs or contradicts the claim.
3. **Weigh.** A logistic regression turns those scores into one call per abstract. Its class weights were
   chosen by cross-validation on the training claims only.

The claims, abstracts and human labels are from [SciFact](https://github.com/allenai/scifact) (Allen Institute for AI).

## Results

On the 300 SciFact dev claims, none of which were used for training:

| | |
| --- | --- |
| Verdict matches the human label | 170 of 300 |
| Always guessing the most common label | 124 of 300 |

Where a right abstract exists, how often search finds it:

| Search | top 1 | top 3 | top 10 |
| --- | --- | --- | --- |
| Keywords | 72% | 84% | 94% |
| Meaning | 63% | 82% | 92% |
| Both | 69% | 89% | 95% |

Honest reading of these numbers:

- It beats guessing, but it is still wrong more than four times in ten. The most common mistake is missing
  evidence that is there and calling the claim unsettled. It is a reading aid, not medical advice.
- Plain keyword search is better than the embedding model at putting the right paper first. Combining them
  only wins from the top three onward.
- It only knows the abstracts in this one corpus, so most everyday claims will come back unsettled.

![An abstract with the deciding sentence highlighted](docs/reading.png)

## Run it

Needs Python 3.10+, Node 22 and about 2 GB of free memory.

```sh
pip install -r requirements.txt
python -m scripts.setup          # downloads SciFact and the models, then indexes (a few minutes)
cd web && npm install && npm run build && cd ..
uvicorn claimcheck.api:app --port 8111
```

Open http://localhost:8111. `python -m scripts.train` retrains the verdict model and rewrites
`data/metrics.json` (about 20 minutes on two CPU cores).

## Tests

```sh
pip install -r requirements-dev.txt
pytest
cd web && npm test
```

The tests need no downloads or models.

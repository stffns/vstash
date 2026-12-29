# Reranking with mLateOn (2026-12-28)

**Question.** Does re-ordering the first 50 hybrid results with LightOn's
multilingual late-interaction model improve them enough to pay for it, and what
does it break?

Script: `experiments/rerank_mlateon.py` (Belebele, 900 questions per language
pair; codes and surnames invented and added to 150 passages). Raw numbers:
`rerank_mlateon.json`. Both columns use vstash's own search with the default
settings of the embedding model. Brackets are 95% intervals, resampling
passages.

## Results

### `lightonai/mDenseOn`

| NDCG@10 | Hybrid | + mLateOn | Difference |
|---|---|---|---|
| Same language | 0.943 | 0.971 | +0.029 [+0.024, +0.034] |
| Question in one language, passages in another | 0.892 | 0.958 | +0.066 [+0.058, +0.074] |
| Passages in five languages mixed | 0.838 | 0.967 | +0.129 [+0.115, +0.143] |

| Found first / in top 5 | Hybrid | + mLateOn |
|---|---|---|
| code | 99% / 99% | 100% / 100% |
| code in question | 25% / 37% | 81% / 81% |
| name | 100% / 100% | 100% / 100% |
| name in question | 56% / 75% | 100% / 100% |

### `jinaai/jina-embeddings-v5-text-nano-retrieval`

| NDCG@10 | Hybrid | + mLateOn | Difference |
|---|---|---|---|
| Same language | 0.947 | 0.972 | +0.024 [+0.019, +0.031] |
| Question in one language, passages in another | 0.923 | 0.961 | +0.038 [+0.031, +0.046] |
| Passages in five languages mixed | 0.883 | 0.968 | +0.085 [+0.073, +0.097] |

| Found first / in top 5 | Hybrid | + mLateOn |
|---|---|---|
| code | 99% / 100% | 100% / 100% |
| code in question | 22% / 35% | 97% / 97% |
| name | 100% / 100% | 100% / 100% |
| name in question | 21% / 60% | 100% / 100% |

### `hotchpotch/bekko-embedding-v1-a25m` (added 2026-12-29)

| NDCG@10 | Hybrid | + mLateOn | Difference |
|---|---|---|---|
| Same language | 0.932 | 0.969 | +0.037 [+0.030, +0.044] |
| Question in one language, passages in another | 0.877 | 0.955 | +0.078 [+0.069, +0.088] |
| Passages in five languages mixed | 0.824 | 0.963 | +0.138 [+0.124, +0.153] |

| Found first / in top 5 | Hybrid | + mLateOn |
|---|---|---|
| code | 100% / 100% | 100% / 100% |
| code in question | 58% / 70% | 91% / 91% |
| name | 100% / 100% | 100% / 100% |
| name in question | 79% / 94% | 100% / 100% |

On the 840 short Spanish notes below: 80.7% -> 95.8% (names the subject),
74.0% -> 92.9% (ordinary question), 11.5% -> 43.0% (vague).

### `BAAI/bge-small-en-v1.5` (vstash's default, English only)

| NDCG@10 | Hybrid | + mLateOn | Difference |
|---|---|---|---|
| Same language | 0.686 | 0.879 | +0.193 [+0.184, +0.203] |
| Question in one language, passages in another | 0.271 | 0.536 | +0.265 [+0.250, +0.281] |
| Passages in five languages mixed | 0.420 | 0.705 | +0.286 [+0.264, +0.308] |

| Found first / in top 5 | Hybrid | + mLateOn |
|---|---|---|
| code | 99% / 99% | 99% / 99% |
| code in question | 11% / 25% | 95% / 95% |
| name | 100% / 100% | 100% / 100% |
| name in question | 19% / 42% | 100% / 100% |

The largest gains, but still below a multilingual embedding model without the
reranker: BGE-small leaves many right passages out of the candidates.

## Other data

Not in the script: private notes, or sets that take too long. mLateOn read only
the first 1024 tokens of each passage in the last three rows.

| | mDenseOn | + mLateOn | Jina v5 nano | + mLateOn |
|---|---|---|---|---|
| 840 invented short Spanish notes, right one first: names the subject | 89.9% | 96.8% | 89.6% | 96.8% |
| ... ordinary question | 85.0% | 93.6% | 84.2% | 93.8% |
| ... vague question | 19.0% | 46.8% | 21.9% | 47.0% |
| Long Spanish passages (SpanishPassageRetrievalS2P, 10 037), NDCG@10 | 0.470 | 0.515 | 0.504 | 0.528 |
| NanoBEIR SciFact + NFCorpus, Spanish | 0.556 | 0.578 (n.s.) | 0.550 | 0.571 (n.s.) |
| NanoBEIR SciFact + NFCorpus, English | 0.582 | 0.608 | 0.577 | 0.605 (n.s.) |

n.s.: the 95% interval of the difference includes zero.

## How the order is decided

- **Similarity alone, not mixed with the hybrid rank.** Fusing both orders (RRF,
  equal weights) keeps about half of the gain on Belebele and on the short
  notes, and is only level on Spanish NanoBEIR.
- **Texts that contain the whole query go first.** On the 10 037 long passages,
  similarity alone found a bare code or surname first 75% of the time, against
  99% for the hybrid search. Part of it was the 1024-token cut; the rest is that
  the model accepts a similar-looking surname. With the rule it is 99%. No
  Belebele question, note question or SpanishPassageRetrieval query is contained
  whole in a candidate, so the rule changes nothing there; on NFCorpus, whose
  queries can be a single word, it moves NDCG@10 by -0.004 to +0.002.
- **50 candidates.** 100 do not help on the short notes.
- **float16 vectors** rank the same as float32; naive int8 lost 0.4 to 3 points.

## Cost

Apple M5 Max, CPU, mDenseOn as the embedding model, median of 40 searches.

| | 840 short notes | 10 037 long passages (~500 tokens) |
|---|---|---|
| Hybrid search | 2.3 ms | 33 ms |
| + mLateOn, vectors stored | 13.7 ms | 53 ms |
| + mLateOn, first search of all | 0.5 s | 7.6 s |
| Encoding, per text | 9 ms | 138 ms |
| Stored vectors, per text | 13 KiB | 194 KiB |

The model is a 1.2 GB download, loads in 0.7 s and takes about 3 GB of RAM.
Memory grows with the square of the text length: 4.7 GB for one of 4096 tokens,
13 GB for one of 8192, hence the 4096-token limit.

## Limits

- It re-orders what the hybrid search found; a text outside the candidates stays
  out.
- mLateOn and mDenseOn come from the same lab, and the NanoBEIR translations too.
- The short notes are invented. Nothing here was measured on real memories.
- A code inside a question is still missed when the hybrid search does not bring
  it into the candidates (19% of them with mDenseOn).

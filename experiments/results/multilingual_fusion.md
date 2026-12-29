# Keyword weight with multilingual models (2026-12-26)

**Question.** With a multilingual model, vstash's hybrid search finds a note in
another language far less often than vector search alone. Why, and can it be
fixed without losing what keywords are good at?

Script: `experiments/multilingual_fusion.py`. Raw numbers:
`multilingual_fusion.json`.

## Cause

Adaptive RRF raises the keyword weight when the query's words are rare in the
store, and a word that is in no document counts as the rarest. A Spanish
question about a French note is all "rare" words, so FTS5 gets about half of
the vote, and the only thing it can match is "de" or "el" in Spanish notes.

## A fixed low weight is not enough

Always giving keywords 0.1 fixes the languages but breaks lookups: an invented
code added to a passage goes from found first 99% of the time to 13-18%. So
the low weight applies only when the keywords carry no real evidence
(`vstash/fusion.py`):

- the best keyword hit contains less than 60% of the query, weighed by IDF, and
- the query has no rare code or name that is in the store (a code with several
  parts, such as `ZX-4821`, must appear whole in some note).

## Results

`dev` is the third of the questions used while designing the rule; `held-out`
is the rest. "Fixed 0.1" is the rejected variant.

### `jinaai/jina-embeddings-v5-text-nano-retrieval`

| NDCG@10 | Adaptive | Fixed 0.1 | Shipped | Shipped - adaptive |
|---|---|---|---|---|
| same / dev | 0.932 | 0.945 | 0.946 | +0.015 [+0.009, +0.020] |
| same / held-out | 0.933 | 0.948 | 0.948 | +0.015 [+0.011, +0.018] |
| cross / dev | 0.595 | 0.928 | 0.918 | +0.323 [+0.298, +0.348] |
| cross / held-out | 0.580 | 0.932 | 0.925 | +0.345 [+0.323, +0.366] |
| mixed / dev | 0.720 | 0.912 | 0.888 | +0.168 [+0.140, +0.197] |
| mixed / held-out | 0.698 | 0.912 | 0.880 | +0.182 [+0.162, +0.204] |

| Found first / in top 5 | Adaptive | Fixed 0.1 | Shipped |
|---|---|---|---|
| code | 99% / 100% | 13% / 21% | 99% / 100% |
| code in question | 22% / 35% | 7% / 12% | 22% / 35% |
| name | 100% / 100% | 18% / 25% | 100% / 100% |
| name in question | 21% / 60% | 11% / 17% | 21% / 60% |

### `lightonai/mDenseOn`

| NDCG@10 | Adaptive | Fixed 0.1 | Shipped | Shipped - adaptive |
|---|---|---|---|---|
| same / dev | 0.919 | 0.946 | 0.943 | +0.024 [+0.018, +0.030] |
| same / held-out | 0.919 | 0.945 | 0.942 | +0.024 [+0.019, +0.028] |
| cross / dev | 0.573 | 0.900 | 0.890 | +0.317 [+0.294, +0.340] |
| cross / held-out | 0.561 | 0.901 | 0.893 | +0.332 [+0.312, +0.352] |
| mixed / dev | 0.638 | 0.881 | 0.847 | +0.209 [+0.181, +0.238] |
| mixed / held-out | 0.616 | 0.878 | 0.834 | +0.218 [+0.196, +0.240] |

| Found first / in top 5 | Adaptive | Fixed 0.1 | Shipped |
|---|---|---|---|
| code | 99% / 99% | 18% / 24% | 99% / 99% |
| code in question | 25% / 37% | 12% / 17% | 25% / 37% |
| name | 100% / 100% | 42% / 47% | 100% / 100% |
| name in question | 56% / 75% | 33% / 43% | 56% / 75% |

### `hotchpotch/bekko-embedding-v1-a25m` (added 2026-12-29)

| NDCG@10 | Adaptive | Fixed 0.1 | Shipped | Shipped - adaptive |
|---|---|---|---|---|
| same / dev | 0.917 | 0.930 | 0.931 | +0.014 [+0.009, +0.020] |
| same / held-out | 0.916 | 0.932 | 0.932 | +0.016 [+0.011, +0.020] |
| cross / dev | 0.574 | 0.881 | 0.872 | +0.298 [+0.275, +0.321] |
| cross / held-out | 0.563 | 0.885 | 0.880 | +0.317 [+0.297, +0.337] |
| mixed / dev | 0.657 | 0.855 | 0.829 | +0.172 [+0.146, +0.198] |
| mixed / held-out | 0.637 | 0.858 | 0.822 | +0.184 [+0.164, +0.206] |

| Found first / in top 5 | Adaptive | Fixed 0.1 | Shipped |
|---|---|---|---|
| code | 100% / 100% | 62% / 67% | 100% / 100% |
| code in question | 58% / 70% | 39% / 47% | 58% / 70% |
| name | 100% / 100% | 79% / 83% | 100% / 100% |
| name in question | 79% / 94% | 63% / 79% | 79% / 94% |

The rule gives up part of what the fixed weight gains on mixed languages
(-0.03 to -0.05) in exchange for lookups that match adaptive RRF exactly. A
stricter variant, which also required the code or name to be in the best
keyword hit, kept 0.02-0.03 more there but found names inside a question less
often (top 5: 75% -> 61% with mDenseOn), so it was dropped.

## Checks on other data

- Long Spanish passages (MTEB SpanishPassageRetrievalS2P) and NanoBEIR SciFact +
  NFCorpus in Spanish and English: changes between -0.003 and +0.000 NDCG@10.
- 840 invented short Spanish notes, not in this repository: vague questions
  0.156 -> 0.459 (mDenseOn) and 0.193 -> 0.478 (Jina); questions that name the
  subject +0.042 and +0.021.
- 10 037 passages, 167 queries: median search time 25.9 -> 26.2 ms.
- BGE-small and multilingual MiniLM lose quality within one language with a
  low keyword weight, so they keep adaptive RRF. EmbeddingGemma-300m,
  multilingual mpnet and multilingual E5 large have not been measured.

## Limits

- Belebele passages are encyclopedic; real memories in several languages may
  behave differently.
- A name typed in lowercase inside a longer question is not recognised as one,
  and capitalised common words (German nouns, all-caps queries) are, which only
  means they keep adaptive RRF.

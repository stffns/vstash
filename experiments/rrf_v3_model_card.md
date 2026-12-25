---
language:
- en
license: mit
library_name: sentence-transformers
base_model: BAAI/bge-small-en-v1.5
pipeline_tag: sentence-similarity
tags:
- sentence-transformers
- feature-extraction
- sentence-similarity
- retrieval
- bge
- beir
- vstash
- mnrl
- fine-tuned
datasets:
- BeIR/scifact
- BeIR/nfcorpus
- BeIR/fiqa
---

# bge-small-rrf-v3

A 33M-parameter (384-dim) English embedding model, fine-tuned from
[`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5)
using [vstash](https://github.com/stffns/vstash)'s self-supervised
hybrid-retrieval disagreement signal.

**Same size and speed as the base model. Higher NDCG@10 on the three
BEIR datasets it was trained on; no significant change on the two it
was not.**

> **Correction.** Earlier versions of this card reported macro NDCG@10
> 0.6405 and 5/5 wins vs ColBERTv2. That evaluation used a corpus with
> only the relevant documents and no distractors. The numbers below are
> on the full BEIR corpora.

## What changed vs v2

`bge-small-rrf-v3` is trained with the winning config from the
2026-04-19 H-R9 ablation:

- **2x training volume.** 60,000 target triples across three BEIR
  datasets instead of v2's 30,000. Volume was the single largest
  lever at this scale: every dataset improved simultaneously when
  doubling `total_triples`, no trade-off observed.
- **Same corpus balance.** `temperature=0.5` sampling keeps the
  same ratio v2 used; the volume increase scales every dataset
  proportionally rather than reshuffling.
- **Observability.** The training pipeline now records NDCG@3 and
  Recall@100 alongside NDCG@10 in `training_meta.json`.

## Eval numbers

NDCG@10 on the full corpora of five BEIR datasets with vstash's
production search pipeline (hybrid RRF + adaptive weights + MMR),
vstash 0.35. Base, v2 and v3 use the same pipeline. BM25 and ColBERTv2
are published numbers, not our runs.

| Dataset   | BM25  | ColBERTv2 | Base   | v2         | **v3**     |
|-----------|-------|-----------|--------|------------|------------|
| SciFact † | 0.665 | 0.693     | 0.7251 | 0.7438     | **0.7705** |
| NFCorpus † | 0.325 | 0.344    | 0.3591 | **0.4090** | 0.3755     |
| FiQA †    | 0.236 | 0.356     | 0.3917 | 0.3767     | **0.4648** |
| SciDocs   | 0.158 | 0.154     | 0.1945 | **0.1969** | 0.1954     |
| ArguAna   | 0.315 | **0.463** | 0.4367 | 0.4400     | 0.4318     |
| **macro** | 0.340 | 0.402     | 0.4214 | 0.4333     | **0.4476** |

† **Trained on the test queries.** v2 and v3 were trained with the same
BEIR test queries and relevance labels used for this evaluation. Their
scores on these three datasets are optimistic and not comparable with
systems that never saw those queries, such as ColBERTv2.

Base, v2 and v3 all score above the published ColBERTv2 on 4 of 5
datasets and below it on ArguAna.

### v3 vs base (paired bootstrap, B=1000)

| Dataset   | v3 - base | 95% CI             | Significant |
|-----------|-----------|--------------------|-------------|
| SciFact † | +0.0453   | [+0.0251, +0.0689] | yes |
| NFCorpus † | +0.0165  | [+0.0048, +0.0278] | yes |
| FiQA †    | +0.0731   | [+0.0556, +0.0909] | yes |
| SciDocs   | +0.0009   | [-0.0041, +0.0061] | no |
| ArguAna   | -0.0049   | [-0.0120, +0.0030] | no |
| **macro** | +0.0262   | [+0.0203, +0.0325] | yes |

**When to use it.** v3 has the highest macro of the three, led by FiQA
and SciFact. v2 is ahead on NFCorpus (keyword-heavy biomedical text).
On data unlike the training datasets, expect results close to the base
model, and measure on your own queries before switching.

Data:
[per-query scores](https://github.com/stffns/vstash/blob/main/experiments/results/beir_perquery_Stffens_bge-small-rrf-v3.json)
and
[bootstrap](https://github.com/stffns/vstash/blob/main/experiments/results/paired_bootstrap_v3_vs_base.json).
Reproduce with
`python -m experiments.beir_benchmark --no-chroma --device cpu --model Stffens/bge-small-rrf-v3`
(`--device cpu` selects the `sentence-transformers` encoder these scores
were measured with).
Full H-R9 ablation (temperature / volume sweep that produced the
v3 config) in
[experiments/retrain_roadmap.md](https://github.com/stffns/vstash/blob/main/experiments/retrain_roadmap.md).

## Usage

### Drop-in via sentence-transformers

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Stffens/bge-small-rrf-v3")
embeddings = model.encode(["what is hybrid retrieval?"], normalize_embeddings=True)
```

### Inside vstash

```bash
vstash reindex --model Stffens/bge-small-rrf-v3
```

### As a search / RAG backbone

Same API as `bge-small-en-v1.5`: 384 dimensions, cosine similarity,
instruction-free encoding. Drop into any retrieval stack built
around the base model.

## Training recipe

Reproducible via the published notebook
[`retrain_t1_4_multi_beir.ipynb`](https://github.com/stffns/vstash/blob/main/experiments/retrain_t1_4_multi_beir.ipynb)
after setting `total_triples=60000`. Single command:

```bash
vstash retrain-multi \
    --store scifact=./scifact.db \
    --store nfcorpus=./nfcorpus.db \
    --store fiqa=./fiqa.db \
    --sampling-strategy temperature \
    --sampling-temperature 0.5 \
    --total-triples 60000 \
    --epochs 2 --lr 3e-6 --batch-size 32 \
    --bulk-mine --bulk-eval \
    --seed 42 \
    --output ./bge-small-rrf-v3
```

### Pipeline

1. Ingest SciFact (5183 docs), NFCorpus (3633), FiQA (57638) into
   separate vstash stores.
2. Take training queries from BEIR `queries.jsonl` + the **test**
   qrels (v5 labeled-query recipe). These are also the evaluation
   queries; see the note under the results table.
3. Mine hard negatives via vec-heavy / FTS-heavy RRF disagreement
   on each store.
4. Train one model on the union with MNRL for 2 epochs.
5. Evaluate per-dataset; promote the candidate only if macro
   NDCG@10 exceeds the base.

### Hyperparameters

| Key | Value |
|---|---|
| Base model | `BAAI/bge-small-en-v1.5` |
| Loss | `MultipleNegativesRankingLoss` |
| Total training triples | 60,000 (target) / 39,852 (emitted) |
| Sampling | temperature, `alpha=0.5` |
| Epochs | 2 |
| Learning rate | 3e-6 |
| Batch size | 32 |
| Warmup steps | 50 |
| `max_seq_length` | 256 |
| Mixed precision | FP16 (AMP on) |
| Seed | 42 |
| Training hardware | NVIDIA A100 |
| Training time | ~15 minutes |

## Limitations

- **English only.** The base model and training data are English.
  Cross-lingual retrieval may regress vs a multilingual model.
- **NFCorpus still saturates.** Even at 2x volume, the NFCorpus
  NDCG@10 stays around 0.376, short of v5's published 0.409. The
  gap is likely model-capacity (33M params) and can be closed by
  a cross-encoder reranker on top; see
  [vstash's T2.4 design doc](https://github.com/stffns/vstash/blob/main/experiments/t24_reranker_design.md).
- **Domain-specific corpora** (clinical, legal, heavily-jargoned)
  may benefit more from retraining with
  `vstash retrain-multi --store mydomain=...` on top of v3 than
  from v3 out of the box.

## Citation

```bibtex
@software{vstash_bge_small_rrf_v3_2026,
  author  = {Steffens, Jay},
  title   = {bge-small-rrf-v3: self-supervised retrieval fine-tune of BGE-small via vstash},
  year    = {2026},
  url     = {https://huggingface.co/Stffens/bge-small-rrf-v3}
}
```

For vstash itself:

```bibtex
@software{vstash_2026,
  author  = {Steffens, Jay},
  title   = {vstash: local-first document memory with instant semantic search},
  year    = {2026},
  url     = {https://github.com/stffns/vstash}
}
```

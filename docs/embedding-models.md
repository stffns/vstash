# Embedding Models

vstash uses [FastEmbed](https://github.com/qdrant/fastembed) for local embeddings — no API calls, no server, fully in-process.

---

## Supported Models

### English-only

| Model | Dimensions | Speed | Quality | Notes |
|-------|-----------|-------|---------|-------|
| `BAAI/bge-small-en-v1.5` (default) | 384 | ~700 ch/s | Great | Best speed/quality ratio |
| `Stffens/bge-small-rrf-v3` | 384 | ~700 ch/s | **Best** | Self-tuned, macro NDCG@10 0.6405 on 5-dataset BEIR. 5/5 wins vs ColBERTv2. Recommended default. |
| `Stffens/bge-small-rrf-v2` | 384 | ~700 ch/s | Great | Previous self-tune. Retains NFCorpus advantage over v3 (0.4325 vs 0.3927); pick it only if NFCorpus-like keyword retrieval dominates your workload. |
| `Stffens/bge-small-rrf-lme-v1` | 384 | ~700 ch/s | Domain-specific | Chat-memory specialist. Trained on 398 labeled LongMemEval queries via the gated retrain loop. +3.79pp R@5 (95% CI [+1.72, +6.19]) on n=102 holdout vs vanilla BGE-small. **Use when your corpus is primarily chat sessions / agent memory.** Not recommended for general BEIR-style retrieval; this is a domain-specialised model, not a universal embedder. See [paper v2 Section 6](../paper/v2/vstash-paper-v2.md) for the case study. |
| `BAAI/bge-base-en-v1.5` | 768 | ~300 ch/s | Excellent | |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | ~300 ch/s | Excellent | |

> **Current pick for general retrieval (2026-04-19):** `Stffens/bge-small-rrf-v3` is a BGE-small model fine-tuned with vstash's own hybrid retrieval disagreement signal using the H-R9 winning config (`temperature=0.5, total_triples=60000`). Same 384 dims, same speed as the base model; macro NDCG@10 0.6405 across SciFact + NFCorpus + SciDocs + FiQA + ArguAna (vs 0.6246 for v2, 0.6118 for base). Both v2 and v3 beat ColBERTv2 on all 5 BEIR datasets under this pipeline. Switch in with `vstash reindex --model Stffens/bge-small-rrf-v3`, or fine-tune on your own data via `vstash retrain` (see [docs/retrain.md](retrain.md)).
>
> **Current pick for chat memory (2026-04-27):** `Stffens/bge-small-rrf-lme-v1` is the eval-gated chat-memory specialist (LongMemEval, n=102 holdout +3.79pp R@5 over vanilla). v3 is BEIR-tuned and *regresses* on chat memory by -2.45pp NDCG@10; if your corpus is conversational, prefer lme-v1 or run your own gated retrain (see [docs/retrain.md](retrain.md)). This split is the headline finding of paper v2 -- benchmark-quality retrieval does not transfer across domains, so per-domain models beat universal embedders.

### Multilingual

| Model | Dimensions | Languages | Speed | Quality |
|-------|-----------|-----------|-------|---------|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 50+ | ~600 chunks/s | Great |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | 50+ | ~250 chunks/s | Excellent |
| `intfloat/multilingual-e5-large` | 1024 | 100+ | ~100 chunks/s | Best |

| `jinaai/jina-embeddings-v5-text-nano-retrieval` | 768 | multilingual | ~10 passages/s (long passages) | **Best measured on Spanish** |
| `embeddinggemma-300m` | 768 | 100+ | ~4 passages/s (long passages) | Excellent |

**Recommendation:** For **retrieval over a non-English memory** (Spanish measured), use `jinaai/jina-embeddings-v5-text-nano-retrieval`. On MTEB `SpanishPassageRetrievalS2P` (10 037 passages, 167 queries) it roughly doubles the default model:

| Model | dense NDCG@10 | hybrid NDCG@10 | dense Recall@100 | passages/s | query p50 |
|---|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` (default) | 0.252 | 0.279 | 0.563 | 31 | 2.8 ms |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0.255 | 0.316 | 0.738 | 135 | 2.4 ms |
| `embeddinggemma-300m` | 0.424 | 0.472 | 0.930 | 3.7 | 5.8 ms |
| **`jina-embeddings-v5-text-nano-retrieval`** | **0.517** | **0.505** | **0.952** | 9.5 | 4.7 ms |

*Apple M5 Max CPU, `python -m experiments.probe_jina_v5_nano_es`; raw numbers in `experiments/results/jina_v5_nano_es.json`. The passages are long (hundreds of tokens), so passages/s understates throughput on short notes. vstash's Gemma backend does not add EmbeddingGemma's task prompts, which likely costs it some quality here.*

Things to know before switching to Jina v5 nano:

- **License: CC BY-NC 4.0** (non-commercial). Fine for personal memory; check before shipping it in a product.
- **Asymmetric prompts are handled for you**: queries are embedded as `Query: ...`, stored chunks as `Document: ...` (also through the `vstash serve --warm` daemon).
- **Runs on onnxruntime + tokenizers**, no torch and no `trust_remote_code`. First use downloads ~850 MB (pinned revision) to `~/.vstash/models/` (`VSTASH_MODELS_DIR` overrides).
- **Hybrid does not help it**: on the Spanish set, adding FTS5 cost 0.012 NDCG@10, while it lifts the weaker models. Consider `retrieval_mode="vec_only"` if your own queries agree.
- **Recalibrate relevance tiers**: `relevance_tier` / `min_relevance` thresholds are calibrated on BGE-small.

For **general-purpose** multilingual corpora where ingest speed matters more than retrieval quality, `paraphrase-multilingual-MiniLM-L12-v2` keeps the 384 dimensions of the default model and embeds ~4x faster than it on long passages. On Spanish retrieval its dense NDCG@10 only matches the English default (0.255 vs 0.252) but its Recall@100 is clearly higher (0.738 vs 0.563), and through the hybrid pipeline it is ahead (0.316 vs 0.279).

---

## Known weakness: `paraphrase-multilingual-MiniLM` on clinical / specialized domains

Observed in production use on a medical-document corpus (msdlocal). This model has a **specific, reproducible weakness** that is not captured by standard MTEB benchmarks:

**Symptom.** Vector distances for clinical-domain queries are diffuse — cosine distances collapse into a narrow range around 0.85–1.00 even for genuinely relevant documents. The default distance cutoff (1.15× best distance) then either eliminates relevant results or passes almost everything, producing either empty result sets or noise.

**Why it happens.** The model was trained on general-purpose paraphrase pairs; specialized vocabularies (clinical, legal, heavily-jargoned technical domains) push query and document embeddings into a crowded neighborhood where the model cannot discriminate. Cross-lingual recall (e.g. Spanish query against English document) is notably worse than the model's aggregate benchmarks suggest.

**Diagnostic signal.** If `miss_analysis()` (v0.21) consistently reports `vector_search: not_found` or `distance_cutoff: failed` on queries where the target document is provably FTS-reachable, that is the fingerprint of this weakness. Run the same query with `retrieval_mode="fts_only"` (v0.33.0+) — if it surfaces the document, the vector side is the problem, not your corpus or your query. The symmetric `retrieval_mode="vec_only"` is useful for the opposite debug path: "does pure semantic search reach the target without FTS help?".

**Mitigations** (in order of effort):

1. **Use `retrieval_mode="fts_only"` for the query.** If the term you care about is literal (drug name, diagnosis code, SKU), keyword search alone is often sufficient and the fastest fix. See the `retrieval_mode` parameter on `Memory.search()` and `Memory.ask()` (v0.33.0+). The legacy `fts_only=True` bool was removed in v0.35.0 (#281); callers must now use the enum string.
2. **Relax the distance cutoff.** Pass a larger `distance_cutoff` (e.g. 1.5 or 2.0) on specific queries to let more vector candidates reach RRF fusion. FTS5 + RRF will usually re-rank the noise down.
3. **Pin the RRF weights toward FTS.** Use `vec_weight=0.2, fts_weight=0.8` on `Memory.search()` to trust keyword matching over the diffuse vector signal for this query only — adaptive RRF will still kick in for the next query with default weights.
4. **Switch models.** `paraphrase-multilingual-mpnet-base-v2` (768 dims) handles specialized vocabularies noticeably better at ~2× the embedding cost. `intfloat/multilingual-e5-large` is the strongest multilingual option we have tested.
5. **Run `vstash reindex --model <better-model>`** to re-embed the whole corpus with a stronger model. One-time cost, permanent fix.

**What does not reliably help.** Increasing `top_k` expands the candidate pool (it scales as `top_k × 10`), which can marginally help when distances are *borderline* — a few more chunks survive the cutoff and compete in RRF. But in the pathological diffuse-embedding case (cosine ~0.85–1.00), every candidate exceeds the cutoff ratio and a larger `top_k` changes nothing. Boosting recency (`recency_boost`) is strictly post-RRF — it multiplies a score that was already too low to rank, so it cannot rescue chunks the vector path eliminated.

**Current state.** Since v0.26, vstash **does** auto-detect this failure mode at runtime: when the vector pool is empty after the distance cutoff and FTS5 has results, the pipeline transparently collapses to FTS-only scoring with `vec_weight=0.0, fts_weight=1.0` and increments the `adaptive_rrf_vector_empty_fallback_total` metric. See `docs/observability.md` for the alerting recipe and [#156](https://github.com/stffns/vstash/issues/156) for the design discussion.

---

## Changing the Model

In `vstash.toml`:

```toml
[embeddings]
model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

Then re-embed your existing chunks:

```bash
vstash reindex
```

The `reindex` command drops and recreates the vector index with the new model's dimensions, re-embeds all chunks in batches, and shows a progress bar. Text, metadata, and FTS index are preserved. For languages with accents, also switch the keyword index: see [`fts_tokenizer`](configuration.md#keyword-search-with-accents-fts_tokenizer).

Options:

```bash
vstash reindex                          # uses model from vstash.toml
vstash reindex --model BAAI/bge-base-en-v1.5  # override model
vstash reindex --batch-size 128         # smaller batches (less RAM)
vstash reindex --yes                    # skip confirmation prompt
```

---

## When to upgrade dimensions

| Corpus size | Recommended dims | Model |
|-------------|:---:|-------|
| < 5,000 chunks | 384 | `bge-small-en-v1.5` or `multilingual-MiniLM` |
| 5,000 - 50,000 | 768 | `bge-base-en-v1.5` or `multilingual-mpnet` |
| 50,000+ | 1024 | `multilingual-e5-large` |

Higher dimensions give better discrimination between semantically similar chunks, but the improvement is negligible on small corpora. Search latency scales linearly with dimensions (~0.3ms at 384, ~0.7ms at 1024).

---

## Backend Selection

On Apple Silicon Macs, vstash can use MLX for GPU-accelerated embeddings:

```toml
[embeddings]
backend = "mlx"   # "onnx" (default, portable) | "mlx" (Apple Silicon) | "auto"
```

`auto` (the default) uses MLX when available, falling back to ONNX.

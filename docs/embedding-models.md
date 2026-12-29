# Embedding Models

vstash uses [FastEmbed](https://github.com/qdrant/fastembed) for local embeddings — no API calls, no server, fully in-process.

---

## Supported Models

### English-only

| Model | Dimensions | Speed | Quality | Notes |
|-------|-----------|-------|---------|-------|
| `BAAI/bge-small-en-v1.5` (default) | 384 | ~700 ch/s | Great | Best speed/quality ratio |
| `Stffens/bge-small-rrf-v3` | 384 | ~700 ch/s | Great | Self-tuned. Macro NDCG@10 0.4476 on 5-dataset BEIR vs 0.4214 for the default; the gain is on the three datasets it was trained on (see below). |
| `Stffens/bge-small-rrf-v2` | 384 | ~700 ch/s | Great | Previous self-tune. Retains NFCorpus advantage over v3 (0.4090 vs 0.3755); pick it only if NFCorpus-like keyword retrieval dominates your workload. |
| `Stffens/bge-small-rrf-lme-v1` | 384 | ~700 ch/s | Domain-specific | Chat-memory specialist. Trained on 398 labeled LongMemEval queries via the gated retrain loop. +3.79pp R@5 (95% CI [+1.72, +6.19]) on n=102 holdout vs vanilla BGE-small. **Use when your corpus is primarily chat sessions / agent memory.** Not recommended for general BEIR-style retrieval; this is a domain-specialised model, not a universal embedder. See [paper v2 Section 6](../paper/v2/vstash-paper-v2.md) for the case study. |
| `BAAI/bge-base-en-v1.5` | 768 | ~300 ch/s | Excellent | |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | ~300 ch/s | Excellent | |

> **General retrieval:** start with the default `BAAI/bge-small-en-v1.5`. `Stffens/bge-small-rrf-v3` is the same model fine-tuned with vstash's hybrid retrieval disagreement signal (`temperature=0.5, total_triples=60000`): same 384 dims, same speed. On the full BEIR corpora its macro NDCG@10 is 0.4476 (v2: 0.4333, default: 0.4214), and all three beat the published ColBERTv2 numbers on 4 of 5 datasets. The gain comes from SciFact, NFCorpus and FiQA, whose test queries were used in training; on SciDocs and ArguAna there is no significant change. Try it on your own data with `vstash reindex --model Stffens/bge-small-rrf-v3`, or fine-tune with `vstash retrain` (see [docs/retrain.md](retrain.md#track-record)).
>
> **Current pick for chat memory (2026-04-27):** `Stffens/bge-small-rrf-lme-v1` is the eval-gated chat-memory specialist (LongMemEval, n=102 holdout +3.79pp R@5 over vanilla). v3 is BEIR-tuned and *regresses* on chat memory by -2.45pp NDCG@10; if your corpus is conversational, prefer lme-v1 or run your own gated retrain (see [docs/retrain.md](retrain.md)). This split is the headline finding of paper v2 -- benchmark-quality retrieval does not transfer across domains, so per-domain models beat universal embedders.

### Multilingual

| Model | Dimensions | Languages | Speed | Quality |
|-------|-----------|-----------|-------|---------|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 50+ | ~600 chunks/s | Great |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | 50+ | ~250 chunks/s | Excellent |
| `intfloat/multilingual-e5-large` | 1024 | 100+ | ~100 chunks/s | Best |
| `jinaai/jina-embeddings-v5-text-nano-retrieval` | 768 | multilingual | ~10 passages/s (long passages) | **Best measured on Spanish** |
| `lightonai/mDenseOn` | 768 | en, es, fr, de, it, pt, sv, no, ar | about the same as Jina v5 nano | Excellent, Apache 2.0; below Jina v5 nano on Spanish passages |
| `hotchpotch/bekko-embedding-v1-a25m` | 384 | 100+ | faster than the default on notes, 28.6 passages/s (long passages) | Very good, MIT; **the light option** |
| `embeddinggemma-300m` | 768 | 100+ | ~4 passages/s (long passages) | Excellent |

**Recommendation:** for memories in one or several languages other than English, start with `hotchpotch/bekko-embedding-v1-a25m`: as fast as the default model, same vector size, and close to the two large ones ([details](#bekko-the-light-multilingual-option)). If you can spare the time and disk, the large ones rank short notes and Spanish passages better. For **retrieval over a non-English memory** (Spanish measured), use `jinaai/jina-embeddings-v5-text-nano-retrieval`. On MTEB `SpanishPassageRetrievalS2P` (10 037 passages, 167 queries) it roughly doubles the default model:

| Model | dense NDCG@10 | hybrid NDCG@10 | dense Recall@100 | passages/s | query p50 |
|---|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` (default) | 0.252 | 0.279 | 0.563 | 31 | 2.8 ms |
| `paraphrase-multilingual-MiniLM-L12-v2` | 0.255 | 0.316 | 0.738 | 135 | 2.4 ms |
| `embeddinggemma-300m` | 0.424 | 0.472 | 0.930 | 3.7 | 5.8 ms |
| `mDenseOn` | 0.455 | 0.473 | 0.897 | 8.5 | 7.9 ms |
| `bekko-embedding-v1-a25m` | 0.462 | 0.461 | 0.912 | 28.6 | 2.5 ms |
| **`jina-embeddings-v5-text-nano-retrieval`** | **0.517** | **0.505** | **0.952** | 9.5 | 4.7 ms |

*Apple M5 Max CPU, `python -m experiments.probe_jina_v5_nano_es`; raw numbers in `experiments/results/jina_v5_nano_es.json`. The passages are long (hundreds of tokens), so passages/s understates throughput on short notes. vstash's Gemma backend does not add EmbeddingGemma's task prompts, which likely costs it some quality here.*

Things to know before switching to Jina v5 nano:

- **License: CC BY-NC 4.0** (non-commercial). Fine for personal memory; check before shipping it in a product.
- **Asymmetric prompts are handled for you**: queries are embedded as `Query: ...`, stored chunks as `Document: ...` (also through the `vstash serve --warm` daemon).
- **Runs on onnxruntime + tokenizers**, no torch and no `trust_remote_code`. First use downloads ~850 MB (pinned revision) to `~/.vstash/models/` (`VSTASH_MODELS_DIR` overrides).
- **Hybrid does not help it**: on the Spanish set, adding FTS5 cost 0.012 NDCG@10, while it lifts the weaker models. vstash therefore gives keywords a low weight with this model unless they carry real evidence (see [Memories in several languages](#memories-in-several-languages)). Consider `retrieval_mode="vec_only"` if your own queries agree.
- **Relevance tiers are calibrated for it** (`high_max` 0.803 / `medium_max` 0.857, from `experiments/calibrate_relevance_tiers.py`); override with `[relevance]` for your own corpus.

### Memories in several languages

With Jina v5 nano, mDenseOn and bekko, vstash lowers the weight of keyword search unless the query's keywords carry real evidence. Otherwise a question in one language finds the notes that share its common words instead of the right note in another language. NDCG@10 on Belebele (human translations; the 600 questions not used to choose the rule):

| Case | Jina v5 nano: before | now | mDenseOn: before | now | bekko: without the rule | with it |
|---|---|---|---|---|---|---|
| Question and notes in the same language (7 languages) | 0.933 | 0.948 | 0.919 | 0.942 | 0.916 | 0.932 |
| Question in one language, notes in another | 0.580 | 0.925 | 0.561 | 0.893 | 0.563 | 0.880 |
| Notes in five languages mixed | 0.698 | 0.880 | 0.616 | 0.834 | 0.637 | 0.822 |

*`python -m experiments.multilingual_fusion`; write-up in `experiments/results/multilingual_fusion.md`.* Searches for a code or a name return the same as before. For another multilingual model, set [`[search] keyword_weight`](configuration.md#search) and check it on your own data.

The optional [reranker](configuration.md#rerank) goes further. On all 900 questions, notes in five languages mixed go from 0.883 to 0.968 with Jina v5 nano, from 0.838 to 0.967 with mDenseOn and from 0.824 to 0.963 with bekko, at the cost of 3 GB of RAM and more disk.

### bekko: the light multilingual option

`hotchpotch/bekko-embedding-v1-a25m` covers 100+ languages with only 25M of its 123M parameters at work per text (the rest is the vocabulary table). It keeps the 384 dimensions of the default model and downloads 235 MB on first use:

```bash
vstash reindex --model hotchpotch/bekko-embedding-v1-a25m
```

Then set `model = "hotchpotch/bekko-embedding-v1-a25m"` under `[embeddings]` in `vstash.toml`.

| Hybrid search | `bge-small-en-v1.5` | multilingual MiniLM | bekko | `mDenseOn` |
|---|---|---|---|---|
| Notes in five languages mixed, NDCG@10 | 0.420 | 0.610 | 0.822 | 0.834 |
| Question in one language, notes in another, NDCG@10 | 0.271 | 0.505 | 0.880 | 0.893 |
| Long Spanish passages, NDCG@10 | 0.279 | 0.316 | 0.461 | 0.473 |
| Short Spanish notes, right one first | 62% | 77% | 81% | **90%** |

*First two rows: Belebele, the 600 held-out questions (BGE-small: all 900). Last row: 840 invented notes and questions that name the subject, not in this repository.*

- **Its weak spot is short notes**: with ordinary questions the right one comes first 74% of the time, against 85% with mDenseOn. The [reranker](configuration.md#rerank) closes most of that gap (93% against 94%).
- **English does not get worse**: on NanoBEIR SciFact + NFCorpus it is level with the default model (+0.008 [-0.023, +0.041]).
- **Measured on Apple Silicon only.** Its author advises against ONNX Runtime, which vstash uses, on x86 CPUs: on a Ryzen 9 7950X it was 6 times slower than OpenVINO. Check the speed there before a large reindex.
- Relevance tiers are calibrated (`high_max` 0.791 / `medium_max` 0.835), but they rarely flag an off-topic question. With this model a cut at 0.65 catches most of them and keeps 99.6% of the good answers: see `experiments/results/relevance_tiers_calibration.md`.

### mDenseOn: multilingual under Apache 2.0

`lightonai/mDenseOn` (307M parameters, trained on nine languages) is the option when Jina's non-commercial license is a problem; for personal use Jina v5 nano still ranks Spanish passages better. Against the default model, on NanoBEIR SciFact + NFCorpus translated to each language (100 queries, hybrid search):

| Language | `bge-small-en-v1.5` | `mDenseOn` | Difference (95% CI) | bekko | Difference (95% CI) |
|---|---|---|---|---|---|
| German | 0.389 | **0.530** | +0.142 [+0.082, +0.204] | 0.486 | +0.097 [+0.041, +0.157] |
| Spanish | 0.451 | **0.557** | +0.106 [+0.058, +0.159] | 0.544 | +0.093 [+0.042, +0.148] |
| French | 0.473 | **0.567** | +0.095 [+0.049, +0.147] | 0.547 | +0.075 [+0.034, +0.119] |
| Portuguese | 0.472 | **0.567** | +0.095 [+0.047, +0.147] | 0.560 | +0.089 [+0.046, +0.135] |
| English | 0.573 | 0.583 | +0.010 [-0.020, +0.042] | 0.581 | +0.008 [-0.023, +0.041] |

*NDCG@10, `python -m experiments.multilingual_nanobeir --report`. The translations are machine-made and published by LightOn, which also trained mDenseOn, so this checks language coverage; it is not an independent ranking.*

**Setup.** LightOn publishes PyTorch weights only. Export them to ONNX once (downloads 1.2 GB, checks the result against the original and writes to `~/.vstash/models/`), then re-embed:

```bash
uv run https://raw.githubusercontent.com/stffns/vstash/main/experiments/export_mdenseon_onnx.py export
vstash reindex --model lightonai/mDenseOn
```

Then set `model = "lightonai/mDenseOn"` under `[embeddings]` in `vstash.toml`.

**Cost** on an Apple M5 Max CPU (`python -m experiments.embed_speed`):

| Model | query p50 | 50-word note | 500-word text | peak memory, search / indexing |
|---|---|---|---|---|
| `bge-small-en-v1.5` | 2.4 ms | 4.9 ms | 34 ms | 0.3 / 0.4 GB |
| `jina-embeddings-v5-text-nano-retrieval` | 5.6 ms | 7.5 ms | 81 ms | 0.8 / 1.8 GB |
| `mDenseOn` | 6.7 ms | 8.5 ms | 84 ms | 0.9 / 2.4 GB |
| `bekko-embedding-v1-a25m` | 2.1 ms | 2.5 ms | 25 ms | 0.8 / 1.2 GB |

mDenseOn's vectors take twice the space of the default model (768 dimensions). The `query: ` / `document: ` prefixes are added for you, and relevance tiers are calibrated (`high_max` 0.698 / `medium_max` 0.727; stricter values that also catch off-topic questions are in `experiments/results/relevance_tiers_calibration.md`).

Where the speed of ingesting long texts matters more than retrieval quality, `paraphrase-multilingual-MiniLM-L12-v2` keeps the 384 dimensions of the default model and embeds ~4x faster than it on long passages. On Spanish retrieval its dense NDCG@10 only matches the English default (0.255 vs 0.252) but its Recall@100 is clearly higher (0.738 vs 0.563), and through the hybrid pipeline it is ahead (0.316 vs 0.279).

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

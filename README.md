# vstash

[![PyPI](https://img.shields.io/pypi/v/vstash)](https://pypi.org/project/vstash/)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10+-blue)]()
[![CI](https://github.com/stffns/vstash/actions/workflows/ci.yml/badge.svg)](https://github.com/stffns/vstash/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/stffns/vstash/graph/badge.svg)](https://codecov.io/gh/stffns/vstash)

**Local document memory with hybrid retrieval.** Single SQLite file. Zero cloud dependencies for search. Beats the published ColBERTv2 numbers on **4/5 [BEIR](https://github.com/beir-cellar/beir) datasets** with the default model, no fine-tuning. ~50 ms p50 at 50K chunks on Apple Silicon with the optional `snapvec` backend (~73 ms on the default sqlite-vec for dense corpora).

```bash
pip install vstash
vstash add paper.pdf notes.md https://example.com/article
vstash search "what's the main argument?"
```

---

## Retrieval Quality

| Dataset | Docs | vstash (default model) | vstash (`rrf-v3`) | ColBERTv2 | BM25 |
|---------|:----:|:----------------------:|:-----------------:|:---------:|:----:|
| SciFact | 5.2K | 0.7251 | **0.7705** † | 0.693 | 0.665 |
| NFCorpus | 3.6K | 0.3591 | **0.3755** † | 0.344 | 0.325 |
| SciDocs | 25.7K | 0.1945 | **0.1954** | 0.154 | 0.158 |
| FiQA | 57.6K | 0.3917 | **0.4648** † | 0.356 | 0.236 |
| ArguAna | 8.7K | 0.4367 | 0.4318 | **0.463** | 0.315 |
| **Macro** | | 0.4214 | **0.4476** | 0.402 | 0.340 |

*NDCG@10 on the full [BEIR](https://github.com/beir-cellar/beir) corpora through the production search pipeline (hybrid RRF + adaptive weights + MMR), vstash 0.35. Default model: `BAAI/bge-small-en-v1.5`. ColBERTv2 and BM25 are published numbers, not our runs.*

*† [`bge-small-rrf-v3`](https://huggingface.co/Stffens/bge-small-rrf-v3) was trained on the test queries of these three datasets, so those scores are optimistic and not comparable with systems that never saw them. On SciDocs and ArguAna, which it was not trained on, it shows no significant change over the default model ([paired bootstrap](experiments/results/paired_bootstrap_v3_vs_base.json)). Per-query data: [default](experiments/results/beir_perquery_BAAI_bge-small-en-v1.5.json), [v3](experiments/results/beir_perquery_Stffens_bge-small-rrf-v3.json). Reproduce with `python -m experiments.beir_benchmark --no-chroma --device cpu [--model Stffens/bge-small-rrf-v3]`, which needs `sentence-transformers` (the encoder these scores were measured with).*

*Correction: earlier versions of this table showed higher v3 scores (macro 0.6405, 5/5 vs ColBERTv2). They came from an evaluation whose corpus held only the relevant documents, without the rest of each dataset as distractors.*

---

## How It Works

```
Query --> Embed --+--> Vector ANN (sqlite-vec) --+
                  |                               +--> Adaptive RRF --> MMR Dedup --> Results
                  +--> FTS5 BM25 ----------------+
```

- **Hybrid search**: vector + keyword, fused via Reciprocal Rank Fusion.
- **Adaptive RRF**: IDF-based per-query weights. Rare terms boost keywords, common terms boost vectors.
- **MMR dedup**: diverse sections from long documents, not redundant chunks from one.
- **Self-tuned, gated**: `vstash retrain` fine-tunes embeddings from your own disagreement signal; the eval gate refuses regressions.

---

## Install

```bash
pip install vstash                    # SDK + search
pip install 'vstash[ingest]'          # + PDF, DOCX, PPTX parsing
pip install 'vstash[serve]'           # + web UI (vstash serve)
pip install 'vstash[all]'             # everything
```

---

## Usage

```bash
# Ingest: files, folders, URLs
vstash add report.pdf ~/notes/ https://arxiv.org/abs/2310.06825

# Search: local, no API key
vstash search "what is the proposed method?"

# Ask: needs a local LLM, auto-detects Ollama / LM Studio
vstash ask "summarize the key findings"
vstash chat                           # interactive

# Fine-tune on your own corpus (eval-gated, refuses regressions)
vstash retrain
vstash reindex --model ~/.vstash/models/retrained
```

---

## Python SDK

```python
from vstash import Memory

mem = Memory(project="my_agent")
mem.add("docs/spec.pdf")
mem.remember("OAuth uses PKCE for public clients", title="auth-notes")

results = mem.search("deployment strategy", top_k=5)
for r in results:
    print(r.text, r.score, r.collection, r.tags, r.added_at)

answer = mem.ask("What are the system requirements?")
```

---

## Commands

```
vstash add <file/dir/url>    Add documents to memory
vstash remember "<text>"     Ingest text directly
vstash search "<query>"      Semantic search (free, local)
vstash ask "<question>"      Answer from your documents (needs LLM)
vstash chat                  Interactive Q&A
vstash list                  Show all documents
vstash stats                 Memory statistics
vstash forget <file>         Remove a document
vstash retrain               Fine-tune embeddings on your data
vstash reindex               Re-embed with a new model
vstash rebuild-fts           Switch the keyword tokenizer (accents)
vstash rerank-index          Prepare the store for the optional reranker
vstash watch <dir>           Auto-ingest on file changes
vstash serve                 Web UI on localhost
vstash check [--repair]      Integrity check and repair
vstash config                Show configuration
vstash profile <cmd>         Manage named profiles
vstash journal <cmd>         Cross-session agent memory
```

---

## MCP Server

16 tools for Claude Desktop, Claude Code, Cursor, or any MCP client:

```bash
vstash-mcp                            # start MCP server
```

```json
{
  "mcpServers": {
    "vstash": {
      "command": "vstash-mcp"
    }
  }
}
```

---

## Self-Supervised Embedding Refinement

vstash can tune its own embedding model to your corpus, without any human labels.

```bash
vstash retrain                        # generate training pairs + fine-tune
vstash reindex --model ~/.vstash/models/retrained
```

**How it works, in one paragraph.** When you search your corpus, the vector and keyword halves of the pipeline sometimes rank different documents at the top. Those disagreements are a free signal: the document each half picked is probably relevant, the one only one half picked might not be. vstash turns this into training pairs and fine-tunes the embedding model on them. The run is eval-gated: it evaluates the candidate against the base model on a held-out slice of your corpus and refuses to save a model that performs worse.

Published models trained with this pipeline, on the full BEIR corpora:

| Release | Training recipe | 5-dataset BEIR macro NDCG@10 | What landed alongside |
|---------|-----------------|------------------------------|------------------------|
| base `bge-small` | no fine-tune | 0.4214 | reference |
| [`rrf-v2`](https://huggingface.co/Stffens/bge-small-rrf-v2) | 76k triples, ad-hoc scripts | 0.4333 | first paper-grade result; still the NFCorpus specialist |
| [`rrf-v3`](https://huggingface.co/Stffens/bge-small-rrf-v3) | 60k triples via `retrain-multi` CLI, `temperature=0.5`, eval gate | **0.4476** | H-R9 ablation picked the config empirically; H-R7 seeded RNGs make it reproducible; H-R5 reports NDCG@3 + Recall@100 so regressions are visible before they ship |

The default model and both fine-tunes beat the published ColBERTv2 numbers on 4/5 datasets; all three lose on ArguAna. v3's macro gain over the default is +0.026 (95% CI [+0.020, +0.032]) and comes entirely from SciFact, NFCorpus and FiQA, the datasets whose test queries v2 and v3 were trained on. **It is a trade, not a strict upgrade**: v3 wins on FiQA (0.4648 vs 0.3767) and SciFact, v2 on NFCorpus (0.4090 vs 0.3755). On other data, start from the default model and measure before switching, or run `vstash retrain` on your own corpus. The eval gate also catches losers: hypothesis H-R3 (hard-negative margin filter) regressed macro -2.49pp, the candidate was refused, the branch was closed without merging.

See the [Retrieval Quality](#retrieval-quality) table, [docs/retrain.md](docs/retrain.md) for the full recipe and per-version breakdown.

Requires `sentence-transformers`, `torch`, and `accelerate`:

```bash
pip install 'sentence-transformers>=3' torch 'accelerate>=1.1.0'
```

---

## Privacy

| Component | Data leaves machine? |
|---|---|
| Embeddings (FastEmbed) | Never |
| Search (sqlite-vec + FTS5) | Never |
| Inference (Ollama/LM Studio) | Never |
| Inference (Cerebras/OpenAI) | Yes (query + context sent to API) |

Search is always private. Use a local LLM for fully private answers.

---

## Paper

[vstash: Local-First Hybrid Retrieval with Adaptive Fusion for LLM Agents](paper/vstash-paper.md)

Adaptive RRF, self-supervised embedding refinement, a negative result on post-RRF scoring, and the production substrate all in one place. PDF build at `paper/arxiv/vstash.pdf`.

---

## Documentation

| Guide | Description |
|---|---|
| [How It Works](docs/how-it-works.md) | Search pipeline, chunking, RRF |
| [Configuration](docs/configuration.md) | Full TOML reference |
| [Embedding Models](docs/embedding-models.md) | Model comparison, `vstash retrain` |
| [MCP Server](docs/mcp-server.md) | 16 tools for LLM agents |
| [Experiments](docs/experiments.md) | BEIR benchmarks, ablations |

---

## Experiments

| Experiment | Key Result | Command |
|---|---|---|
| [BEIR Benchmark](experiments/beir_benchmark.py) | Default model: 4/5 BEIR datasets above published ColBERTv2, 5/5 above BM25. Same counts with `bge-small-rrf-v3`. See [Retrieval Quality](#retrieval-quality). | `python -m experiments.beir_benchmark --no-chroma` |
| [Retrain (eval-gated)](docs/retrain.md) | Fine-tune your embedding model on your own corpus, refuses regressions | `vstash retrain --help` |
| [Pipeline latency](experiments/vstash_pipeline_ivfpq_bench.py) | At N=50K real BGE corpus on M4 Pro: sqlite-vec 73 ms, snapvec 53 ms, snapvec-ivfpq 51 ms p50; identical NDCG@10 (~0.716) | `python -m experiments.vstash_pipeline_ivfpq_bench --n 50000` |
| [Relevance Signal](experiments/relevance_signal_beir.py) | F1=0.996 cross-domain | `python -m experiments.relevance_signal_beir` |

---

## What's New in v0.40

- **Opt-in search options for a wider first stage** (v0.40) -- for callers that put a reranker behind the search and care that the right chunk is *in* the list more than where. `lexical_gate=True` stops the keyword side from voting when it has no real evidence for the query (vague or paraphrased queries); `mmr_lambda=None` switches the same-document diversity penalty off (`1.0` is a hard one-chunk-per-document cap, not "off"); `min_vec_keep` and `drop_stopwords` round it out. All off by default: default ranking is unchanged. On 840 held-out Spanish notes the right note is in the top 50 for 71.8 % of vague queries vs 59.4 % with defaults (#526).
- **Configurable FTS5 tokenizer** (v0.40) -- `VstashStore(fts_tokenizer=...)` for new indexes and `rebuild_fts(tokenizer)` to switch an existing one without re-embedding. `porter unicode61 remove_diacritics 2` folds case and accents (the default `porter ascii` indexes "¿Quién" as the single token `¿quién`) and is identical to the default on English (#526).
- **Claim status and validity on memories** (v0.40) -- documents carry `status`, `source_ref`, `valid_from` / `valid_until` and `supersedes`; a fact without a source is stored as `sin-fuente` instead of passing for knowledge, and superseded, refuted or expired claims are hidden from search but kept for history. `Memory.retire` / `Memory.restore`, `include_retired=True` (#525).
- **Opt-in local judge around `ask`** (v0.40) -- `[judge] enabled = true` runs a small local decision model that skips the LLM call when the retrieved context does not hold the answer, and flags unsupported claims in the reply (#518).
- **`min_relevance` "nothing found" gate** (v0.40) -- return an empty list instead of the closest off-topic chunks when the best vector match is weak (#521).
- **Built-in `jina-embeddings-v5-text-nano-retrieval`** (v0.40) -- multilingual 768d backend on onnxruntime, no torch (#522).
- **Search usage log and query-conditioned usage prior** (v0.40) -- searches record what they returned and callers report what they used; an opt-in prior boosts documents that similar past searches marked used.

## What's New in v0.39

- **Cross-document near-duplicate collapse** (v0.39) -- MMR only penalises chunks of the *same* document, so a corpus holding many near-identical **documents** (audit logs, mirrored notes, a file ingested repeatedly) could fill every result slot with restatements of one answer. `dedup_threshold=0.95` drops a chunk whose cosine similarity to an already-kept, higher-ranked chunk is at or above the threshold, regardless of document. Opt-in: the default leaves ranking untouched. Available on `VstashStore.search`, `Memory.search`, MCP `vstash_search`, and CLI `vstash search --dedup 0.95` (#509).
- **Query cache correctness fix** (v0.39) -- with `[cache] query_cache_size > 0`, a filtered search (`filters={"not": {...}}`) could be served the cached results of the *unfiltered* query, because the filter tree was missing from the cache key entirely (#509).
- **Tier-0 content-hash dedup on `remember`** (v0.39) -- re-ingesting byte-identical content is now a NOOP instead of a re-chunk plus re-embed (#429).
- **Atomic content updates + autocommit connection** (v0.39) -- `Memory.update(text=...)` replaces every chunk through `add_documents_batch`, and the SQLite connection runs in autocommit with explicit `BEGIN IMMEDIATE` so a write lock is never held open across a read (#423, #424, #430).
- **Frozen result models** (v0.39) -- the query LRU cache hands out shared objects, so every result model is now immutable; one caller can no longer corrupt another's cached entry (#427).
- **Python 3.13 in CI** (v0.39) -- tested on 3.10 through 3.13, matching the classifiers (#431).

## What's New in v0.37

- **`Memory.update()` — in-place document mutation** (v0.37) -- update a stored doc without re-adding it. `Memory.update(path, title=..., tags=...)` runs a single atomic metadata `UPDATE` (no re-chunking, no embedding); `Memory.update(path, text=...)` re-chunks + re-embeds and replaces every chunk while preserving all other metadata. CLI `vstash update <path> [--text|--title|--tags]` (`--text -` for stdin); MCP `vstash_update` (#365).
- **`Memory.prune()` + `Memory.compact()`** (v0.37) -- housekeeping. `Memory.prune(before="30d", collection=..., tags=...)` deletes filter-scoped documents (an unfiltered call raises rather than wiping everything); `Memory.compact(before=...)` runs prune + VACUUM + FTS optimize in one pass. `before` accepts `"30d"` / `"2w"` / `"24h"` or an ISO date. CLI `vstash compact`; MCP `vstash_compact` (#366).
- **Tag filters in search** (v0.37) -- pass `tags="alpha"` or `tags=["alpha", "beta"]` (OR semantics, comma-anchored so `alpha` never matches `alphabet`) to `Memory.search`, `VstashStore.search`, MCP `vstash_search`, and `VstashRetriever`. `Memory.journal_recall` also gains `--after` / `--before` date filters. CLI `vstash search --tag alpha --tag beta` (#106, #364).
- **MMR dedup speedup** (v0.37) -- the dedup hot path now uses swap-pop removal + pre-grouped same-doc siblings, a measured 1.15x–1.19x end-to-end on `store.search()` with real BGE-small embeddings. Ranking output is unchanged (#363).
- **Services-layer architecture** (v0.37) -- web / MCP / CLI / SDK now route search and ask through one shared `validate -> embed -> search -> expand` path (`vstash/services/`), backed by a `VstashError` domain error tree, a `VectorBackend` Protocol, and a built-in embed-model registry (#326, #327, #328, #330, #334–#336).

## What's New in v0.36

- **`chat.ask_full()` returning `AskResult`** (v0.36) -- new public API surfaces the reasoning trace and token usage that `ask()` previously discarded. Cerebras `gpt-oss-120b` populates `result.reasoning`; Ollama qwen3 thinking-mode uses `message.thinking`; OpenAI-compat servers (vLLM, DeepSeek, Together, xAI Grok, OpenAI o1/o3) read `reasoning_content`. `ask()` keeps its `-> str` contract via a thin wrapper -- zero call-site change for existing code. Also exposed as `Memory.ask_full()`. Drives Merken Phase 2 distillation pipeline.
- **Centralized store construction** (v0.36) -- `open_store_for_config(cfg)` is the single entry point used by CLI, MCP, web, SDK, journal, and federated search. Previously each surface duplicated the `StorageConfig -> VstashStore` wiring and silently dropped IVFPQ tuning fields on some paths (#297).
- **`vec_only` long-query distance cutoff fix** (v0.36) -- `retrieval_mode="vec_only"` now applies the same long-query relaxation as `hybrid`; ArguAna `vec_only` jumped from NDCG@10 = 0.0013 (1403/1406 zero) to 0.4250. Hybrid mode and all paper / model-card numbers untouched (#304).
- **Bug fixes** (v0.36) -- `Memory.add(collection=None)` falls back to schema default instead of crashing on the NOT NULL constraint (#296); `vstash retrain --synthesize-queries` no longer crashes on Ollama / Cerebras backends (#294); web uploads now persist under `~/.vstash/uploads/<uuid>-<safe-name>` instead of pointing at deleted temp paths (#295).

## What's New in v0.35

- **`bge-small-rrf-lme-v1` chat-memory specialist** (v0.35) — fine-tuned on 398 labeled LongMemEval queries through the eval-gated retrain loop. +3.79pp R@5 on n=102 holdout vs vanilla BGE-small. Use when your corpus is primarily chat sessions / agent memory.
- **Eval-gated labeled retrain** (v0.35) — `vstash retrain --training-queries train.jsonl --eval-queries eval.jsonl` accepts user-supplied `(query, relevant_paths)` JSONL and refuses to save fine-tunes that regress NDCG@10 on the holdout. See [docs/retrain.md](docs/retrain.md).
- **`vstash why` miss analysis** (v0.33) — diagnose why an expected document did not surface for a query. Traces vector pool, distance cutoff, FTS match, RRF fusion, MMR, and context-expansion stages with parameter suggestions. Auto-logs misses on empty / low-relevance searches.
- **`retrieval_mode` enum** (v0.33) — `Literal["hybrid", "vec_only", "fts_only"] = "hybrid"` on `Memory.search`, `Memory.ask`, `VstashStore.search`, and MCP tools. `vec_only` is the symmetric branch to `fts_only`. Default stays `hybrid`. Legacy `fts_only=True` boolean was removed in v0.35.
- **Custom encoder resolver hook** (v0.34) — `register_encoder_resolver(fn)` lets callers plug LoRA-adapted, locally fine-tuned, or otherwise unnamable encoders into the embed pipeline. See [docs/embedding-models.md](docs/embedding-models.md).
- **Cosine metric in `vec_chunks`** (v0.34) — sqlite-vec virtual table now uses cosine distance (was L2 before; v1 DBs migrate in place atomically on first open). Fixed a latent bug where non-unit-normalized models silently mis-ranked.
- **Persistent embedder daemon** (v0.32) — `vstash serve --warm` pre-loads the embedding model and exposes `/api/embed` on `localhost:8585`. CLI and SDK clients auto-detect and delegate; cold start drops from ~2 s to ~5 ms.

See [CHANGELOG](CHANGELOG.md) for full version history.

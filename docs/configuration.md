# Configuration Reference

vstash loads configuration from `vstash.toml` in the following order:

1. `VSTASH_CONFIG` environment variable (if set)
2. `./vstash.toml` in the current directory
3. `~/.vstash/vstash.toml` (global)
4. Built-in defaults

Run `vstash config` to see your active settings.

---

## `[inference]`

Controls which LLM backend is used for `vstash ask` and `vstash chat`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `backend` | string | `"local"` | `"local"` (auto-detect, default), `"ollama"`, `"cerebras"`, or `"openai"` |
| `model` | string | `"auto"` | Model name. Only used by `"cerebras"` backend; ignored when `"local"`, `"ollama"`, or `"openai"` (which use their own `model` setting) |

```toml
[inference]
backend = "local"  # auto-detects Ollama, LM Studio, or any local OpenAI-compatible server
model = "auto"

# To use a specific backend instead:
# backend = "cerebras"
# model = "llama3.1-8b"
```

> **Note:** Inference is only needed for `ask` and `chat`. Search works 100% locally with no LLM. When `backend = "local"`, vstash probes Ollama (port 11434), LM Studio (ports 1234, 8080), and LocalAI (port 8081) in order, using the first that responds.

---

## `[cerebras]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `api_key` | string | `""` | Cerebras API key |

```toml
[cerebras]
api_key = ""  # prefer CEREBRAS_API_KEY env var
```

> **Security:** Prefer the `CEREBRAS_API_KEY` environment variable over storing the key in `vstash.toml`, which may be committed to version control.

---

## `[ollama]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `host` | string | `"http://localhost:11434"` | Ollama server URL |
| `model` | string | `"qwen3.5:9b"` | Ollama model name |

```toml
[ollama]
host = "http://localhost:11434"
model = "qwen3.5:9b"
```

---

## `[openai]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `api_key` | string | `""` | OpenAI API key |
| `model` | string | `"gpt-4o-mini"` | OpenAI model name |
| `base_url` | string | `null` | Custom base URL for OpenAI-compatible APIs |

```toml
[openai]
api_key = ""  # prefer OPENAI_API_KEY env var
model = "gpt-4o-mini"
# base_url = "https://my-proxy.example.com/v1"  # optional
```

> **Security:** Prefer the `OPENAI_API_KEY` environment variable.

---

## `[embeddings]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `model` | string | `"BAAI/bge-small-en-v1.5"` | FastEmbed model name |
| `backend` | string | `"auto"` | `"onnx"` (portable), `"mlx"` (Apple Silicon GPU), or `"auto"` |

```toml
[embeddings]
model = "BAAI/bge-small-en-v1.5"
backend = "auto"
```

See [Embedding Models](embedding-models.md) for model comparison and notes on changing models.

---

## `[chunking]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `size` | int | `1024` | Max tokens per chunk |
| `overlap` | int | `128` | Token overlap between chunks (fixed-window fallback) |
| `top_k` | int | `5` | Chunks retrieved per query |
| `code_aware` | bool | `true` | Split code files at function/class boundaries instead of fixed windows |

```toml
[chunking]
size = 1024
overlap = 128
top_k = 5
code_aware = true
```

When `code_aware` is enabled, source code files are split at top-level function and class definitions using a 3-tier backend: tree-sitter AST (25+ languages, requires `pip install vstash[treesitter]`) → parso AST (Python, included by default) → regex (Python, JS/TS, Go, Rust, Java). Non-code files use semantic chunking (Markdown headers → paragraphs → fixed-window fallback).

**Per-document override:** Chunk size can be overridden per document via the SDK or CLI without changing the config file:

```python
# SDK — larger chunks for medical/legal documents
mem = Memory(project="medical", chunk_size=2048, chunk_overlap=256)
mem.add("protocol.pdf")  # uses 2048
mem.add("code.py", chunk_size=512)  # per-file override
```

```bash
# CLI
vstash add paper.pdf --chunk-size 2048 --chunk-overlap 256
```

Validation: `chunk_size` must be positive, `chunk_overlap` must be non-negative and less than `chunk_size`.

---

## `[retrieval]`

*Added in v0.33.0.* Search strategy selection. The `mode` parameter is a per-call flag, not a TOML setting -- the default is `"hybrid"` and rarely needs to be changed at config level. Documented here for reference.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `retrieval_mode` | `Literal["hybrid", "vec_only", "fts_only"]` | `"hybrid"` | Search strategy. `hybrid` = vector + FTS5 + adaptive RRF (default). `vec_only` = semantic search only, skips FTS5 (forces `vec_weight=1.0, fts_weight=0.0`). `fts_only` = keyword search only, skips vector ANN. |

Per-call usage (SDK, MCP, store):

```python
from vstash import Memory

mem = Memory(project="default")

mem.search("error code E401")  # hybrid (default)
mem.search("conceptual paraphrase", retrieval_mode="vec_only")  # skip FTS5
mem.search("DRG-470", retrieval_mode="fts_only")  # skip vector ANN
```

Use `vec_only` when keyword noise dominates (e.g. legal/clinical queries where literal-token matches mislead) and you want pure semantic ranking. Use `fts_only` when you have a known literal token (drug name, error code, SKU, hash) and the vector path adds nothing. Use `hybrid` (default) for everything else -- the adaptive IDF weighting dynamically adjusts the balance per query.

> **Note (v0.35.0+):** the legacy `fts_only=True` boolean parameter was removed in v0.35.0 (#281). Callers must now use `retrieval_mode="fts_only"` instead. v0.33.0 -- v0.34.x emitted a `DeprecationWarning` for the bool form.

---

## `[recency]`

*Added in v0.19.0.* Temporal recency boost for agentic memory. See [Recency Boost & Temporal Filters](scoring.md) for details.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `boost` | float | `0.0` | Default recency boost multiplier. 0.0 = off, 0.5 = mild, 1.0 = strong. Applied as `score *= (1 + boost * exp(-0.05 * days_ago))` |

```toml
[recency]
boost = 0.0   # off by default — pure retrieval unaffected
# boost = 0.5 # mild recency bias for agentic memory
# boost = 1.0 # strong recency bias
```

The `recency_boost` parameter can also be set per-call in `store.search()`, `Memory.search()`, and `vstash_search` MCP tool, overriding the config default. `vstash_ask` supports temporal filters but not recency boost.

### Temporal filters

`added_after` and `added_before` parameters are available on all search surfaces (store, SDK, MCP). These are per-call only — no config setting.

```python
mem.search("meeting notes", added_after="2024-06-01", added_before="2024-12-31")
```

### Exact-match substring filter

`exact_match` is a per-call substring post-filter that bypasses FTS5 tokenization. It's applied after the full hybrid pipeline, so candidate pool sizing ignores it — pass a larger `top_k` when the substring is selective.

```python
# Case-insensitive by default (casefold compare).
mem.search("policy", exact_match="rate-limit")

# Strict compare for code identifiers / casing-sensitive terms.
mem.search("api", exact_match="RateLimit", exact_match_case_sensitive=True)
```

```bash
vstash search "policy" --exact-match "rate-limit"
vstash search "api" --exact-match "RateLimit" --exact-match-case-sensitive
```

Use this when FTS5 stemming / lowercasing would eat a term you care about (code identifiers, punctuation-heavy strings, specific casing). Part of issue #106.

---

## `[observability]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `slow_query_ms` | float | `100.0` | Search queries slower than this threshold log to stderr with their query, latency, and result count. Set to 0 to log every query (debug). |
| `auto_miss_hint` | bool | `true` | When a search returns empty or an all-low-tier result set, persist a lightweight `miss_hint` JSON on the `search_events` row. Consumed by `vstash why --recent` for post-hoc diagnosis. Added in issue #157 part 3. |
| `log_search_results` | bool | `true` | Usage log. Every adapter-facing search (SDK `Memory.search`, MCP `vstash_search` / `vstash_ask`, web `/api/search`, CLI `ask` / `chat` / `search`) records the ranked chunk ids it returned in the `search_results` table and exposes the `event_id` (`SearchResults.event_id`, `"event_id"` in MCP / web JSON). Callers report what they used with `Memory.mark_used(event_id, chunk_id)`, MCP `vstash_mark_used`, or `POST /api/search/used`; `Memory.export_usage()` / `VstashStore.export_usage_labels()` turn that into (query, chunk, rank, used) training rows. Query-cache hits are logged (the caller still saw them); `VstashStore.search` called directly, `explain`, `miss_analysis` and federated search are not. Measured cost: +0.11 ms median per search on a 5 000-chunk store. Set `false` to opt out. |
| `search_log_max_events` | int | `10000` | Rolling cap on `search_events` rows; older events and their `search_results` rows are pruned on every insert. `vstash compact --before X` also drops events older than `X`, and deleting a document drops the rows that point at its chunks. |

---

## `[usage_prior]`

Opt-in, query-conditioned usage prior. When on, each search looks for logged searches whose query embedding has cosine `>= tau` to the current query and in which a result was marked used (`Memory.mark_used`, MCP `vstash_mark_used`, `POST /api/search/used`). Each document those searches used gets `uses = sum(similarity x used chunks)`, and the candidates are re-scored as `score * (1 + beta * log1p(uses))` before the `top_k` cut. A search with no similar past search returns exactly the ranking it would with the prior off.

```toml
[usage_prior]
enabled = true   # default false
# tau = 0.9            # query-query cosine threshold (the safety knob)
# beta = 2.0           # boost strength
# max_neighbors = 20   # similar past searches consulted
# candidate_pool = 50  # candidates re-scored when a similar search exists
```

| Key | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Apply the prior to adapter searches (SDK, MCP, web, CLI `search` / `ask`). `Memory.search(..., usage_prior=True/False)` overrides it per call. |
| `tau` | float | `0.9` | Minimum query-query cosine for a past search to count. Lowering it reaches more queries but boosts answers to merely related questions: at `0.8` FiQA lost 0.026 NDCG@10 in the probe. |
| `beta` | float | `2.0` | Boost strength. `0` disables the prior. |
| `max_neighbors` | int | `20` | Cap on similar past searches consulted per query. |
| `candidate_pool` | int | `50` | Candidates re-scored when a similar past search exists (clamped to `limits.max_top_k`, never below `top_k`), so a used document just outside `top_k` can still be promoted. |

Each returned result carries `usage_boost` (the multiplier applied; `1.0` = untouched, `None` when the prior did not run), and `vstash search --explain` prints it. The defaults come from `experiments/results/usage_prior_probe.md`: on BEIR with a noisy simulated log, `tau = 0.9`, `beta = 2.0` (chosen on dev by a rule that caps every dataset's loss) lifted SciFact NDCG@10 0.727 -> 0.761 while queries whose answers were never used moved by at most 0.001. They have not yet been re-validated on real agent logs.

The prior reads the usage log, so it needs `observability.log_search_results` (each logged event stores its query vector, 1.5 KB at 384 dims, ~15 MB at the 10 000-event cap). `vstash reindex` clears stored query vectors, since they belong to the old model. Cost on a 5 000-chunk store with 10 000 logged events: about +0.1-0.8 ms when no similar past search exists (the past vectors are cached in memory); about +9 ms when one does, which is the price of ranking the 50-candidate pool instead of `top_k`.

## `[relevance]`

Every search is labelled `high` / `medium` / `low` from the best match's cosine
distance (MCP `relevance`, the CLI warning, `min_relevance`, the usage log).
Distances live on a different scale per embedding model, so the cutoffs are per
model: BGE-small (and any model vstash has no calibration for) uses
`0.4513` / `0.4802`; calibrated models use their own values from
`vstash.relevance.MODEL_RELEVANCE_THRESHOLDS`. Override them for your corpus:

```toml
[relevance]
high_max = 0.50     # best distance <= high_max  -> "high"
medium_max = 0.58   # best distance <= medium_max -> "medium", above -> "low"
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `high_max` | float | model default | Upper cosine distance of the `high` tier |
| `medium_max` | float | model default | Upper cosine distance of the `medium` tier |

Either key may be set alone; the other keeps the model default. The resolved
pair must satisfy `0 < high_max <= medium_max <= 2` or the config fails to load.

**What the tiers detect.** They flag *off-topic* queries: `low` means the best
match is about as far away as a question from an unrelated domain. They do not
detect a question about something your store covers but never recorded; that
usually still lands in `high`. See
`experiments/results/relevance_tiers_calibration.md`.

## `[search]`

Weight of the keyword side of hybrid search when the query's keywords carry no
real evidence. Adaptive RRF gives FTS5 up to 60% of the vote, which with a
multilingual model buries a note written in another language under notes that
merely share "de" or "el" with the question.

```toml
[search]
keyword_weight = 0.1          # or "adaptive" to switch it off
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `keyword_weight` | float 0-1 or `"adaptive"` | per model | `0.1` for `jinaai/jina-embeddings-v5-text-nano-retrieval`, `lightonai/mDenseOn` and `hotchpotch/bekko-embedding-v1-a25m`; every other model, BGE-small included, stays on plain adaptive RRF. `vstash config` shows the value in use. |

The low weight is **not** applied, and adaptive RRF decides as before, when:

- the best keyword hit contains at least 60% of the query (weighed by how rare
  each word is), or
- the query has a rare code or name that is in the store: a word with a digit,
  or with a capital letter past the first word. A code with several parts
  (`ZX-4821`) must appear whole in some note. A name typed in lowercase inside
  a longer question is not recognised.

It never raises the keyword weight, and does nothing when a call pins
`vec_weight` / `fts_weight` or uses another `retrieval_mode`. No reindex is
needed. Measured in `experiments/results/multilingual_fusion.md`.

## `[rerank]`

Optional second step: LightOn's multilingual mLateOn (Apache 2.0) re-orders the
first results of the hybrid search by comparing the query with each text token
by token. Off by default.

```toml
[rerank]
enabled = true
# candidates = 50
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Rerank adapter searches (SDK, MCP, web, CLI `search` / `ask`). `Memory.search(..., rerank=True/False)` and `vstash search --rerank/--no-rerank` override it per call. |
| `candidates` | int 2-500 | `50` | First results that are re-ordered (clamped to `limits.max_top_k`, never below `top_k`). Fewer is faster on texts seen for the first time, but vague questions gain less. |

It only re-orders what the hybrid search finds. With an English-only embedding
model such as the default BGE-small, a note in another language may never reach
the candidates: for memories in several languages, use it together with a
[multilingual embedding model](embedding-models.md#memories-in-several-languages).
With notes in five languages mixed, BGE-small goes from 0.420 to 0.705 NDCG@10;
mDenseOn, from 0.838 to 0.967.

**Before turning it on**, run it once over your store:

```bash
vstash rerank-index
```

It downloads the model (1.2 GB) and stores the token vectors of every chunk.
Without it searches still work, but each one encodes the candidates that no
earlier search saw: about 0.5 s for 50 short notes, 8 s for 50 long passages.
Chunks added later are encoded the first time they are candidates, or by running
the command again. `vstash rerank-index --clear` deletes the vectors.

**Cost** on an Apple M5 Max CPU:

| | Short notes | Long passages (~500 tokens) |
|---|---|---|
| Extra time per search, vectors stored | 11 ms | 19 ms |
| Encoding, per text | 9 ms | 0.14 s |
| Extra disk, per text | 13 KB | 194 KB |

It also takes about 3 GB of RAM (up to 5 GB while encoding very long chunks) and
0.7 s to load, which `vstash search` pays on every run and a long-lived process
(MCP, web, SDK) once.

**How it orders.** Texts that contain the whole query go first, so a code or a
surname on its own still finds its text; the rest follow by similarity. The
query must not be a piece of a longer word (`C` is not in `C++`), except in
scripts without spaces between words, such as Japanese or Thai. Each
result carries `rerank_score` (0-1, printed by `vstash search --explain`), while
`score` keeps the scale of the hybrid ranking. The usage prior applies
afterwards. Only the first 4096 tokens of a chunk are read.

**When it does not run.** With `recency_boost` or `retrieval_mode="fts_only"`
the setting is ignored, because the caller asked for another order (an explicit
`rerank=True` still runs it). Federated search (`--all-profiles`) and the
journal never rerank. Neither does a search that `min_relevance` empties. If the
model fails to download or load, vstash logs a warning and returns what the
search would have returned without it.

**Miss analysis stops before it.** `vstash why`, `Memory.miss_analysis` and the
MCP and web versions trace the hybrid search only, so with the reranker on they
can disagree with what a search returns. `vstash search --miss` asks for
`--no-rerank` in that case.

Measured in `experiments/results/rerank_mlateon.md`.

## `[scoring]` (removed)

The frequency+decay scoring pipeline was removed in v0.18.0 (replaced by the simpler `[recency]` boost in v0.19.0), and its config model was dropped entirely afterwards — all `[scoring]` parameters had been silently ignored since v0.18.0. A `[scoring]` section in an existing `vstash.toml` is now reported as an unknown section (warn-on-unknown), not an error, so old files still load. Use `mmr_lambda` per-call on `search()` for intra-document dedup tuning.

---

## `[storage]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `db_path` | string | `"~/.vstash/memory.db"` | Path to SQLite database file |
| `vector_backend` | string | `"sqlite-vec"` | `"sqlite-vec"` (default) or `"snapvec"` (compressed ANN) |
| `snapvec_bits` | int | `4` | Quantization bits for snapvec (2, 3, or 4) |
| `fts_tokenizer` | string | not set | Keyword-index tokenizer (see below). Not set = keep the index's own, or `"porter ascii"` for a new database |

```toml
[storage]
db_path = "~/.vstash/memory.db"
vector_backend = "sqlite-vec"  # or "snapvec" for compressed ANN
# snapvec_bits = 4             # only used when vector_backend = "snapvec"
```

> **snapvec** uses PolarQuant compression for ~8x smaller vector storage at slightly reduced recall. Install with `pip install vstash[snapvec]`. sqlite-vec is the correct default for most users.

### Keyword search with accents (`fts_tokenizer`)

The default tokenizer, `porter ascii`, does not fold accents: "reunion" does not find "reunión", and neither does "REUNIÓN". For Spanish, or any language with accents, use:

```toml
[storage]
fts_tokenizer = "porter unicode61 remove_diacritics 2"
```

| Value | Behaviour |
|-------|-----------|
| `porter ascii` | English stemming, ASCII-only case folding |
| `porter unicode61 remove_diacritics 2` | English stemming, folds case and accents |
| `unicode61 remove_diacritics 2` | Folds case and accents, no stemming |
| `trigram remove_diacritics 1` | Substring matching, any language |

The setting applies when a database is created. To switch an existing one, run:

```bash
vstash rebuild-fts                                                    # value from vstash.toml
vstash rebuild-fts --tokenizer "porter unicode61 remove_diacritics 2"  # or explicit
```

This rebuilds only the keyword index from the stored text; vectors are not recomputed. Until you run it, vstash keeps using the old index and logs a warning.

---

## `[cache]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `query_cache_size` | int | `0` | Maximum cached query results (LRU). 0 = disabled. |

```toml
[cache]
query_cache_size = 128  # cache up to 128 unique queries in memory
```

When enabled, repeated identical searches return instantly from an in-memory LRU cache. The cache is automatically invalidated whenever the corpus changes (add, delete, reindex). Disabled by default so search side effects (access tracking, explain) are never suppressed unless the caller opts in. The cache is skipped for `explain=True` and `miss_analysis()` calls.

---

## `[judge]`

A local decision model around `ask` (`vstash.judge`). Needs `pip install 'vstash[judge]'` (PyTorch, torchvision, transformers); the model (Liquid AI's open d1) downloads from Hugging Face on first use and runs on Apple Silicon (MPS), CUDA or CPU.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | Run the judge around every `ask` (CLI: `--judge/--no-judge` per call) |
| `model` | str | `"LiquidAI/d1-2B"` | Hugging Face id of a d1 decision model |
| `device` | str | `"auto"` | `auto`, `mps`, `cuda` or `cpu` |
| `gate` | bool | `true` | Skip the LLM when the retrieved context does not hold the answer |
| `gate_threshold` | float | `0.4` | Below this P(answerable), reply "not in memory" instead of calling the LLM |
| `verify` | bool | `true` | Check each claim of the reply against the retrieved context |
| `claim_threshold` | float | `0.5` | Below this P(supported), a claim is flagged |
| `max_claims` | int | `20` | Claims checked per reply |
| `verify_adapter` | str | none | Directory of a LoRA fact-checking adapter (`lora.json` + `adapter.safetensors`, needs `peft`), switched on only for claim checks; the gate always reads the base model |

```toml
[judge]
enabled = true
gate_threshold = 0.4
```

**Gate** (before the LLM): one calibrated yes/no read of whether the retrieved chunks can answer the question; below the threshold vstash answers that memory does not hold it, with no inference call. **Verify** (after): the reply is split into sentences and list items, and each gets P(supported by the same context the LLM saw); unsupported ones are flagged in the CLI and returned in `AskResult.judgment` for the SDK, MCP and web. With `enabled = false` the `ask` path is unchanged.

**Measured** (`python -m experiments.judge_squad`, results in `experiments/results/judge_squad.json`): all 35 SQuAD 2.0 validation articles ingested, 100 answerable questions plus 100 of SQuAD's human-written *unanswerable* ones, DeepSeek flash as the LLM. The gate separates the two with AUROC 0.83 (0.91 when retrieval found the gold passage). At `gate_threshold = 0.4` it blocks 75% of unanswerable questions and 20% of answerable ones, yet correct answers stay at 68% with or without the judge: the answerable questions it blocks are the ones the LLM would not have answered correctly anyway (retrieval missed, or the LLM abstained). Wrong answers to unanswerable questions drop from 16% to 10%, and about half of all LLM calls are skipped. Per-claim verification catches facts the context does not contain, but not answers built from real context sentences that miss the question (SQuAD's adversarial cases): it flagged a claim in only 8% of the wrong answers (4% of the correct ones; AUROC 0.58 for the weakest claim), so treat flags as a hallucination signal, not a correctness check. A fact-checking `verify_adapter` (destila's Jev-distilled LoRA, 76.5 vs 75.2 balanced accuracy on the full LLM-AggreFact) does not change this on the same replies (`experiments/results/judge_squad_jev.json`: 12.5% vs 7%, AUROC 0.57): the wrong SQuAD answers are mostly grounded sentences that miss the question, which no groundedness check can catch. Re-tune the threshold on your own questions if your LLM or corpus differ.

---

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `CEREBRAS_API_KEY` | Cerebras API key (preferred over config file) |
| `OPENAI_API_KEY` | OpenAI API key (preferred over config file) |
| `VSTASH_CONFIG` | Path to a specific `vstash.toml` file |

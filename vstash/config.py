"""
config.py — vstash.toml loader with sane defaults.

Resolution order:
  1. vstash.toml in current directory
  2. ~/.vstash/vstash.toml (global)
  3. Built-in defaults

All config sections are Pydantic v2 BaseModel with validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# Mirrors ``vstash.store._common.FTS_TOKENIZERS`` (the store imports this
# module, so it cannot be imported from there); a test keeps them equal.
FtsTokenizer = Literal[
    "porter ascii",
    "porter unicode61 remove_diacritics 2",
    "unicode61 remove_diacritics 2",
    "trigram remove_diacritics 1",
]


class InferenceConfig(BaseModel):
    """Inference backend selection."""

    model_config = ConfigDict(frozen=True)

    backend: Literal["local", "cerebras", "ollama", "openai"] = Field(
        default="local",
        description="Inference backend: 'local' (auto-detect, default), 'ollama', 'cerebras', or 'openai'",
    )
    model: str = Field(
        default="auto",
        description="Model name for the selected backend ('auto' = use first available local model)",
    )


class CerebrasConfig(BaseModel):
    """Cerebras API configuration.

    **Security note**: Prefer setting the ``CEREBRAS_API_KEY`` environment
    variable instead of storing the key in ``vstash.toml``, which may be
    accidentally committed to version control.
    """

    model_config = ConfigDict(frozen=True)

    api_key: str = Field(
        default="", description="Cerebras API key (prefer CEREBRAS_API_KEY env var)"
    )


class OllamaConfig(BaseModel):
    """Ollama local inference configuration."""

    model_config = ConfigDict(frozen=True)

    host: str = Field(default="http://localhost:11434", description="Ollama server URL")
    model: str = Field(default="qwen3.5:9b", description="Ollama model name")


class OpenAIConfig(BaseModel):
    """OpenAI API configuration.

    **Security note**: Prefer setting the ``OPENAI_API_KEY`` environment
    variable instead of storing the key in ``vstash.toml``.
    """

    model_config = ConfigDict(frozen=True)

    api_key: str = Field(default="", description="OpenAI API key (prefer OPENAI_API_KEY env var)")
    model: str = Field(default="gpt-4o-mini", description="OpenAI model name")
    base_url: str | None = Field(
        default=None,
        description="Custom base URL for OpenAI-compatible APIs",
    )
    extra_body: dict[str, object] | None = Field(
        default=None,
        description="Extra JSON body fields passed to chat completions (e.g., chat_template_kwargs for Qwen thinking mode)",
    )


class EmbeddingsConfig(BaseModel):
    """Embedding model configuration.

    Supported models:
      - ``BAAI/bge-small-en-v1.5`` (384 dims, English, fastest — default)
      - ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`` (384 dims, 50+ languages)
      - ``sentence-transformers/paraphrase-multilingual-mpnet-base-v2`` (768 dims, 50+ languages)
      - ``intfloat/multilingual-e5-large`` (1024 dims, 100+ languages, highest quality)
      - ``jinaai/jina-embeddings-v5-text-nano-retrieval`` (768 dims, multilingual,
        best measured on Spanish retrieval; CC BY-NC 4.0)
      - ``lightonai/mDenseOn`` (768 dims, 9 languages, Apache 2.0; needs a one-time
        ONNX export, see ``docs/embedding-models.md``)
      - ``hotchpotch/bekko-embedding-v1-a25m`` (384 dims, 100+ languages, MIT; the
        light multilingual option)

    **Tip**: For multilingual corpora, set
    ``model = "hotchpotch/bekko-embedding-v1-a25m"``
    in ``vstash.toml`` and run ``vstash reindex`` to re-embed existing chunks.
    """

    model_config = ConfigDict(frozen=True)

    model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Embedding model name (use hotchpotch/bekko-embedding-v1-a25m for multilingual)",
    )
    backend: Literal["onnx", "mlx", "auto"] = Field(
        default="auto",
        description="Embedding backend: 'onnx' (portable), 'mlx' (Apple Silicon), or 'auto'",
    )


class ChunkingConfig(BaseModel):
    """Text chunking parameters."""

    model_config = ConfigDict(frozen=True)

    size: int = Field(default=1024, gt=0, description="Tokens per chunk")
    overlap: int = Field(default=128, ge=0, description="Token overlap between chunks")
    top_k: int = Field(default=5, gt=0, description="Chunks retrieved per query")
    code_aware: bool = Field(
        default=True,
        description="Use syntax-aware splitting for code files (functions, classes)",
    )


class StorageConfig(BaseModel):
    """Database storage configuration."""

    model_config = ConfigDict(frozen=True)

    db_path: str = Field(
        default_factory=lambda: os.getenv("VSTASH_DB_PATH") or "~/.vstash/memory.db",
        description="Path to SQLite database file",
    )
    vector_backend: Literal["sqlite-vec", "snapvec", "snapvec-ivfpq"] = Field(
        default="sqlite-vec",
        description=(
            "Vector search backend: 'sqlite-vec' (default, exact), "
            "'snapvec' (flat compressed ANN), "
            "'snapvec-ivfpq' (IVF + residual PQ with fp16 rerank, >=50K chunks)"
        ),
    )
    fts_tokenizer: FtsTokenizer | None = Field(
        default=None,
        description=(
            "FTS5 tokenizer for the keyword index. None = keep the index's own "
            "tokenizer, or 'porter ascii' for a new database. "
            "'porter unicode61 remove_diacritics 2' folds case and accents, so "
            "'reunion' finds 'reunión'. Applies when the index is created; "
            "switch an existing one with ``vstash rebuild-fts``."
        ),
    )
    snapvec_bits: int = Field(
        default=4,
        ge=2,
        le=4,
        description="Quantization bits for snapvec flat backend (2, 3, or 4)",
    )
    ivfpq_nlist: int = Field(
        default=0,
        ge=0,
        le=1024,
        description=(
            "IVF coarse clusters for snapvec-ivfpq. 0 = auto (4 * sqrt(N), "
            "clamped by ``_nlist_for`` to [8, 1024]). Explicit values must "
            "fall in [8, 1024]: values below 8 are rejected at load time by "
            "``_check_ivfpq_nlist`` and values above 1024 by Pydantic's "
            "``le=1024`` field constraint. FAISS rule of thumb: need at "
            "least 30 training vectors per cluster."
        ),
    )
    ivfpq_M: int = Field(
        default=96,
        ge=1,
        description="PQ subspaces for snapvec-ivfpq. Must divide embedding_dim.",
    )
    ivfpq_K: int = Field(
        default=256,
        ge=2,
        le=256,
        description="PQ centroids per subspace for snapvec-ivfpq.",
    )
    ivfpq_rerank_candidates: int = Field(
        default=100,
        ge=0,
        description=(
            "Candidates to rerank with fp16 full-precision cache for "
            "snapvec-ivfpq. 0 disables rerank; 100 typically saturates recall."
        ),
    )
    ivfpq_nprobe: int = Field(
        default=0,
        ge=0,
        description=(
            "Clusters to visit per query. 0 = snapvec default (nlist // 16). "
            "Higher = better recall at linear latency cost."
        ),
    )

    @field_validator("ivfpq_nlist")
    @classmethod
    def _check_ivfpq_nlist(cls, value: int) -> int:
        """Reject explicit nlist values below the FAISS-sane lower bound.

        ``0`` means "auto-derive" and is passed through unchanged. Any
        other value must satisfy the same ``[8, 1024]`` range enforced
        at runtime by ``VstashStore._nlist_for``. Catching this at config
        load time turns a late, cryptic FAISS failure into an early
        validation error that names the offending field.
        """
        if value == 0:
            return value
        if value < 8:
            raise ValueError(
                f"ivfpq_nlist={value} is below the FAISS sane minimum of 8. "
                "Use 0 for auto-derive or a value in [8, 1024]."
            )
        return value


class RecencyConfig(BaseModel):
    """Temporal recency boost for agentic memory.

    When enabled, search results are boosted by a temporal decay factor
    that favors recently created chunks.  This is independent of the
    retrieval pipeline (vector + FTS5 + RRF) — it only biases the final
    ranking toward recency.

    Designed for agentic memory where recent context matters more than
    old context.  Off by default for pure retrieval; the SDK's
    ``Memory.search()`` can enable it per call.

    NOTE: ``boost`` is documented as the default for ``recency_boost`` but is
    not yet wired into the search path — only the per-call ``recency_boost``
    argument is honored today. Wiring the config default end-to-end across the
    adapters (a public-default change) is tracked separately.
    """

    model_config = ConfigDict(frozen=True)

    boost: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Recency boost multiplier (0.0 = off, 0.5 = mild, 1.0 = strong). "
            "Applied as score *= (1 + boost * exp(-0.05 * days_ago))."
        ),
    )


class ObservabilityConfig(BaseModel):
    """Observability and operational metrics settings.

    Controls the built-in metrics registry (counters, gauges,
    histograms) and the slow-query logger.  The metrics registry
    itself is always on and cheap; these settings only control
    the slow-query log threshold and related operational hints.
    """

    model_config = ConfigDict(frozen=True)

    slow_query_ms: float = Field(
        default=100.0,
        ge=0,
        description=(
            "Search queries taking longer than this (in ms) are logged "
            "to stderr with their query text, latency, and result count. "
            "Set to 0 to log every query (debug), or a very high number "
            "to effectively disable."
        ),
    )
    auto_miss_hint: bool = Field(
        default=True,
        description=(
            "Record a lightweight ``miss_hint`` JSON on search_events "
            "rows when a query returns zero results or a result set "
            "entirely in the 'low' relevance tier (above the model's "
            "``medium_max``; see ``vstash.relevance``). "
            "Set to false to skip the extra JSON column write per miss. "
            "The hint is consumed by ``vstash why --recent``. Added in "
            "issue #157 part 3."
        ),
    )
    log_search_results: bool = Field(
        default=True,
        description=(
            "Usage log: record the ranked chunk ids every adapter-facing "
            "search (SDK / MCP / web / CLI via ``vstash.services``) "
            "returned, in the ``search_results`` table, and expose the "
            "``event_id`` so callers can report which results they used "
            "(``Memory.mark_used``). Feeds implicit relevance labels for "
            "retrain. Costs one small write transaction per search; set "
            "to false to opt out."
        ),
    )
    search_log_max_events: int = Field(
        default=10_000,
        ge=1,
        description=(
            "Rolling cap on ``search_events`` rows (and, by cascade, their "
            "``search_results`` rows). Older events are pruned on every "
            "insert."
        ),
    )


class RelevanceConfig(BaseModel):
    """Overrides for the relevance-tier thresholds (``[relevance]``).

    ``relevance_tier`` labels a search "high" / "medium" / "low" from the
    best match's cosine distance. Thresholds are per embedding model (see
    ``vstash.relevance.MODEL_RELEVANCE_THRESHOLDS``); unknown models use the
    BGE-small defaults (0.4513 / 0.4802). Set these to calibrate for your own
    corpus: ``high_max`` / ``medium_max`` are the upper distance bounds of the
    "high" and "medium" tiers. The tiers detect off-topic queries, not
    questions about things the store never recorded.
    """

    model_config = ConfigDict(frozen=True)

    high_max: float | None = Field(
        default=None,
        gt=0.0,
        le=2.0,
        description="Upper cosine distance of the 'high' tier (None = model default)",
    )
    medium_max: float | None = Field(
        default=None,
        gt=0.0,
        le=2.0,
        description="Upper cosine distance of the 'medium' tier (None = model default)",
    )


class SearchConfig(BaseModel):
    """Hybrid-search defaults (``[search]``)."""

    model_config = ConfigDict(frozen=True)

    keyword_weight: Annotated[float, Field(ge=0.0, le=1.0)] | Literal["adaptive"] | None = Field(
        default=None,
        description=(
            "Weight of keyword search when the query's keywords carry no real evidence. "
            "None = the embedding model's value (vstash.fusion.MODEL_KEYWORD_WEIGHTS), "
            "'adaptive' = always plain adaptive RRF."
        ),
    )


class RerankConfig(BaseModel):
    """Optional multilingual reranker, LightOn's mLateOn (``[rerank]``, see ``vstash.rerank``)."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(default=False, description="Rerank adapter searches")
    candidates: int = Field(
        default=50,
        ge=2,
        le=500,
        description="First results of the hybrid search to re-order (never below top_k)",
    )


class UsagePriorConfig(BaseModel):
    """Opt-in query-conditioned usage prior (``[usage_prior]``).

    Boosts documents that past searches *similar to the current one*
    marked as used (``Memory.mark_used``). For each search it finds the
    (at most ``max_neighbors``) logged queries whose embedding cosine to
    the current query is ``>= tau`` and in which a result was used, sums
    ``similarity * uses`` per document, and rescales the candidates as
    ``score * (1 + beta * log1p(uses))`` before the ``top_k`` cut. A
    search with no similar past query is left exactly as it would be
    with the prior off.

    Measured in ``experiments/results/usage_prior_probe.md`` (#515): on
    BEIR with a noisy simulated log, ``tau = 0.9`` / ``beta = 2.0`` --
    picked on dev by a rule that caps each dataset's loss -- lifted
    SciFact hybrid NDCG@10 0.727 -> 0.761 while queries whose answers
    were never used moved by at most 0.001. A *global* (unconditioned)
    popularity boost was rejected there: it trades unseen queries for
    repeat ones. ``tau`` is the safety knob: lowering it to 0.8 cost
    FiQA 0.026. Needs ``observability.log_search_results`` (the prior
    reads the usage log) and is off by default.
    """

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(
        default=False,
        description="Apply the query-conditioned usage prior to adapter searches.",
    )
    tau: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        description="Minimum query-query cosine for a past search to count.",
    )
    beta: float = Field(
        default=2.0,
        ge=0.0,
        description="Boost strength: score *= 1 + beta * log1p(weighted uses).",
    )
    max_neighbors: int = Field(
        default=20,
        ge=1,
        description="Cap on similar past searches consulted per query.",
    )
    candidate_pool: int = Field(
        default=50,
        ge=1,
        description=(
            "Candidates re-scored when a similar past search exists "
            "(clamped to limits.max_top_k, never below top_k)."
        ),
    )


class LimitsConfig(BaseModel):
    """Explicit limits for the public store/search APIs (#133).

    A good substrate is honest about its boundaries.  These limits gate
    inputs that would otherwise crash inside SQLite, sqlite-vec, or the
    embedding model with cryptic errors.  Defaults are intentionally
    generous — they catch pathological inputs without inconveniencing
    realistic ones.

    Each limit is enforced once at the public API boundary in
    :mod:`vstash.validation`; the hot path is unaffected.
    """

    model_config = ConfigDict(frozen=True)

    max_query_chars: int = Field(
        default=10_000,
        gt=0,
        description=(
            "Maximum number of characters allowed in a search query. "
            "Above this, queries are rejected before reaching the embedding "
            "model.  10 000 chars ≈ 2 000 tokens for most tokenizers."
        ),
    )
    max_top_k: int = Field(
        default=1_000,
        gt=0,
        description=(
            "Maximum value of ``top_k`` accepted by ``search()``.  Larger "
            "values would pull a substantial fraction of the corpus into "
            "Python and sort it, with quadratic memory cost."
        ),
    )
    max_distance_cutoff: float = Field(
        default=1_000.0,
        gt=0,
        description=(
            "Maximum value of ``distance_cutoff``.  The default cutoff "
            "in ``search()`` is ~1.15; values above 1 000 are almost "
            "certainly a caller bug."
        ),
    )
    max_recency_boost: float = Field(
        default=100.0,
        gt=0,
        description=(
            "Maximum value of ``recency_boost``.  Sane values are 0.0 to "
            "1.0; the cap exists to prevent float overflow in the decay "
            "formula when callers pass huge numbers."
        ),
    )
    max_path_chars: int = Field(
        default=4_096,
        gt=0,
        description=(
            "Maximum length of a document path.  POSIX ``PATH_MAX`` is "
            "typically 4096; longer paths cannot be opened on most "
            "filesystems anyway."
        ),
    )
    max_chunks_per_document: int = Field(
        default=50_000,
        gt=0,
        description=(
            "Maximum number of chunks a single ``add_document`` call may "
            "ingest.  Above this, the single transaction lock-steps the "
            "whole DB and the right answer is to split the document."
        ),
    )
    max_chunk_chars: int = Field(
        default=1_048_576,  # 1 MiB
        gt=0,
        description=(
            "Maximum size of an individual chunk in characters (default "
            "1 MiB).  A chunk this large is almost always a chunking bug "
            "and would crash the embedding model."
        ),
    )


class CacheConfig(BaseModel):
    """Query result caching configuration."""

    model_config = ConfigDict(frozen=True)

    query_cache_size: int = Field(
        default=0,
        ge=0,
        le=10_000,
        description=(
            "Maximum number of query results to cache in memory (LRU eviction). "
            "0 = disabled (default). 128-512 is a good range for interactive use."
        ),
    )


class JudgeConfig(BaseModel):
    """Local decision model that gates and verifies ``ask`` (see ``vstash.judge``).

    Off by default; needs ``pip install vstash[judge]`` (PyTorch + transformers). The model is
    Liquid AI's open d1 (``LiquidAI/d1-2B``), downloaded from Hugging Face on first use.
    """

    model_config = ConfigDict(frozen=True)

    enabled: bool = Field(default=False, description="Run the judge around every ask")
    model: str = Field(default="LiquidAI/d1-2B", description="Hugging Face id of a d1 model")
    device: str = Field(default="auto", description="auto | mps | cuda | cpu")
    gate: bool = Field(
        default=True, description="Skip the LLM when the context does not hold the answer"
    )
    gate_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Below this P(answerable), reply 'not in memory' instead of calling the LLM",
    )
    verify: bool = Field(default=True, description="Check each claim of the reply")
    claim_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Below this P(supported), a claim is flagged"
    )
    max_claims: int = Field(default=20, ge=1, le=200, description="Claims checked per reply")
    verify_adapter: str | None = Field(
        default=None,
        description="Directory of a LoRA fact-checking adapter (lora.json + adapter.safetensors) "
        "switched on only for claim checks; the gate always reads the base model",
    )


class VstashConfig(BaseModel):
    """Root configuration for vstash.

    **Forward compatibility (#135).** Extra top-level keys in
    ``vstash.toml`` are accepted with a one-time warning instead of
    raising a hard error, so a user on an older vstash with a
    newer-format config file is not blocked from running.  This is the
    one place we deliberately relax Pydantic strictness — every nested
    section keeps its strict schema.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    @model_validator(mode="before")
    @classmethod
    def _warn_on_unknown_top_level_keys(cls, values: object) -> object:
        if not isinstance(values, dict):
            return values
        known = set(cls.model_fields.keys())
        unknown = sorted(k for k in values if k not in known)
        if unknown:
            import logging as _logging

            _logging.getLogger("vstash").warning(
                "vstash.toml contains unknown top-level section(s): %s. "
                "They are ignored by this build of vstash. "
                "If you are on an older vstash, upgrade; if these were "
                "removed intentionally, delete them from vstash.toml.",
                ", ".join(unknown),
            )
        return values

    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    cerebras: CerebrasConfig = Field(default_factory=CerebrasConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    recency: RecencyConfig = Field(default_factory=RecencyConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    usage_prior: UsagePriorConfig = Field(default_factory=UsagePriorConfig)
    relevance: RelevanceConfig = Field(default_factory=RelevanceConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)

    @model_validator(mode="after")
    def _check_relevance_thresholds(self) -> VstashConfig:
        # A [relevance] override is only checkable against the model's
        # defaults (e.g. a lone high_max above the model's medium_max), so
        # validate the resolved pair here, at load, instead of at search time.
        self.relevance_thresholds()
        return self

    def relevance_thresholds(self):
        """Relevance-tier thresholds for the configured embedding model.

        Per-model calibrated values (``vstash.relevance``), with any
        ``[relevance]`` override applied. Pass the result to
        ``relevance_tier(distance, thresholds)``.

        Raises:
            ValueError: The overrides leave ``high_max > medium_max``.
        """
        from .relevance import relevance_thresholds

        return relevance_thresholds(
            self.embeddings.model,
            high_max=self.relevance.high_max,
            medium_max=self.relevance.medium_max,
        )

    def keyword_weight(self) -> float | None:
        """Keyword weight for the configured embedding model (``None`` = adaptive).

        The model's measured value (``vstash.fusion``) unless ``[search]
        keyword_weight`` overrides it.
        """
        from .fusion import keyword_weight

        return keyword_weight(self.embeddings.model, self.search.keyword_weight)

    @property
    def cerebras_api_key(self) -> str:
        """Resolve Cerebras API key from config or environment."""
        return self.cerebras.api_key or os.getenv("CEREBRAS_API_KEY", "")

    @property
    def openai_api_key(self) -> str:
        """Resolve OpenAI API key from config or environment."""
        return self.openai.api_key or os.getenv("OPENAI_API_KEY", "")

    @property
    def db_path(self) -> str:
        """Shortcut to storage.db_path."""
        return self.storage.db_path


# Canonical set of file extensions supported for ingestion.
# Used by ingest_directory() and watch mode — defined here to avoid duplication.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".md",
        ".txt",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".html",
        ".htm",
        ".csv",
    }
)

# Directories always excluded from recursive ingestion and watch mode.
EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".env",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".eggs",
        "*.egg-info",
    }
)

# Safety limits for directory ingestion.
MAX_DIR_FILES = 500
MAX_DIR_BYTES = 200 * 1024 * 1024  # 200 MB


def load_config() -> VstashConfig:
    """Load config from vstash.toml, falling back to defaults.

    Resolution order:
        0. ``VSTASH_CONFIG`` environment variable (if set)
        1. ``./vstash.toml`` in the current directory
        2. ``~/.vstash/vstash.toml`` (global)
        3. Built-in defaults
    """
    candidates: list[Path] = []

    # Allow explicit config path via env var (useful for MCP server)
    env_config = os.getenv("VSTASH_CONFIG")
    if env_config:
        candidates.append(Path(env_config).expanduser())

    candidates.extend(
        [
            Path.cwd() / "vstash.toml",
            Path.home() / ".vstash" / "vstash.toml",
        ]
    )

    raw: dict = {}  # type: ignore[type-arg]
    for path in candidates:
        if path.exists():
            with open(path, "rb") as f:
                raw = tomllib.load(f)
            break

    return VstashConfig.model_validate(raw)

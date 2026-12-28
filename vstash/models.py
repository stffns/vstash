"""
models.py — Typed result models for vstash operations.

All structured data flowing between modules uses Pydantic BaseModel
instead of raw dicts. This ensures validation, type safety, and
clear contracts between layers.

All models are frozen (immutable). This is load-bearing for the v0.31
query LRU cache, which returns the SAME SearchResult instances on a
cache hit: a caller mutating ``r.score`` would otherwise silently
poison every later hit for that query. Use
``result.model_copy(update={...})`` to derive a modified instance
(see ``profile.federated_search`` for the canonical example).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IngestResult(BaseModel):
    """Result of ingesting a single document."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "empty", "skipped", "error"] = Field(description="Ingestion outcome")
    source: str = Field(description="Original file path or URL")
    doc_id: str | None = Field(default=None, description="Hash-based document ID")
    title: str | None = Field(default=None, description="Derived document title")
    chunks: int = Field(default=0, description="Number of chunks generated")
    chars: int = Field(default=0, description="Total character count of source text")
    claim_status: str | None = Field(
        default=None,
        description=(
            "Status the claim schema gave the memory: vigente, sin-fuente, "
            "relato, superado. None for layers that are not claims."
        ),
    )
    superseded: bool | None = Field(
        default=None,
        description=(
            "When supersedes was given: True if the old claim was retired by this "
            "write, False if it had already been retired. None otherwise."
        ),
    )
    elapsed_s: float = Field(default=0.0, description="Ingestion time in seconds")
    error: str | None = Field(default=None, description="Error message if status is 'error'")


class ExplainInfo(BaseModel):
    """Diagnostic breakdown of why a chunk ranked where it did."""

    model_config = ConfigDict(frozen=True)

    vec_rank: int | None = Field(default=None, description="Rank in vector search (0-based)")
    vec_distance: float | None = Field(default=None, description="Cosine distance from query")
    fts_rank: int | None = Field(default=None, description="Rank in FTS5 keyword search (0-based)")
    rrf_vec: float = Field(default=0.0, description="RRF contribution from vector search")
    rrf_fts: float = Field(default=0.0, description="RRF contribution from FTS5 search")
    rrf_total: float = Field(default=0.0, description="Combined RRF score")
    mmr_penalty: float = Field(
        default=0.0, description="MMR applied penalty: (1-lambda)*max_similarity"
    )
    rrf_vec_weight: float | None = Field(
        default=None, description="Adaptive RRF weight applied to vector component"
    )
    rrf_fts_weight: float | None = Field(
        default=None, description="Adaptive RRF weight applied to FTS component"
    )
    fts_terms: list[str] = Field(default_factory=list, description="FTS query terms searched")


class SearchResult(BaseModel):
    """A single search result from hybrid RRF search.

    **Score semantics (#135).**  ``score`` is the Reciprocal Rank
    Fusion score with the canonical constant ``k=60``: for one
    candidate, ``vec_weight * 1/(60 + rank_vec) + fts_weight *
    1/(60 + rank_fts)``.  Concretely:

    - **Range:** typically ``[0, ~0.033]``.  ``1/(60 + 0) ≈ 0.0167``
      is the maximum per component, and recency boost / post-processing
      can push the combined value slightly higher.
    - **Within a single result list, higher means more relevant.**
    - **NOT comparable across queries.**  Two queries can produce
      different score scales because the candidate pool, adaptive RRF
      weights, and post-processing all vary by query.  Do not threshold
      the raw score to gate "is this match good enough?" — use
      ``vstash explain`` or ``vstash relevance`` for that.
    - Min/max within one list may be used for *display* normalization
      (a progress bar, a heatmap) but never as a confidence signal.

    The ``chunk_id`` field is a database row ID and is only valid
    for the current index state — it may change on re-ingest.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: int = Field(
        description="Database row ID of the chunk (valid for current index state; may change on re-ingest)"
    )
    text: str = Field(description="Chunk text content")
    title: str = Field(description="Source document title")
    path: str = Field(description="Source document path")
    chunk: int = Field(description="Chunk sequence number within document")
    score: float = Field(
        description=(
            "RRF score (higher = more relevant within one query). "
            "NOT comparable across queries — see class docstring."
        )
    )
    explain: ExplainInfo | None = Field(
        default=None, description="Diagnostic breakdown (when explain=True)"
    )
    added_at: str | None = Field(default=None, description="ISO timestamp of document ingestion")
    collection: str | None = Field(default=None, description="Named collection")
    tags: str | None = Field(default=None, description="Comma-separated tags from frontmatter")
    layer: str | None = Field(default=None, description="Layer/category from frontmatter")
    status: str | None = Field(
        default=None,
        description=(
            "Claim status: vigente, sin-fuente, superado, refutado, relato. "
            "None only for rows written before the claim schema."
        ),
    )
    source_ref: str | None = Field(
        default=None,
        description="Where the claim comes from: session#turn, file:line, commit, URL+date",
    )
    valid_from: str | None = Field(default=None, description="ISO date from which the claim holds")
    valid_until: str | None = Field(
        default=None, description="ISO date from which the claim no longer holds"
    )
    supersedes: str | None = Field(default=None, description="Document id this claim replaces")
    usage_boost: float | None = Field(
        default=None,
        description=(
            "Multiplier the opt-in usage prior applied to ``score`` "
            "(1.0 = candidate untouched). ``None`` when the prior did not "
            "run for this search (off, or no similar past search)."
        ),
    )
    rerank_score: float | None = Field(
        default=None,
        description=(
            "Similarity the optional reranker ranked this result by (0-1, higher = "
            "closer). ``None`` when it did not run. ``score`` keeps the scale of the "
            "fused ranking."
        ),
    )


class SearchResults(list):  # list[SearchResult]
    """A ``list[SearchResult]`` that also carries the usage-log ``event_id``.

    Returned by :func:`vstash.services.search.search_with_embedding` (and
    therefore ``Memory.search``). It is a plain ``list`` subclass, so every
    existing caller that iterates, indexes or ``len()``s the results keeps
    working. ``event_id`` is the ``search_events`` row the search was
    logged under, to be passed back to ``Memory.mark_used`` /
    ``services.search.mark_used`` when the caller consumes a result.
    ``None`` when logging is disabled
    (``observability.log_search_results = false``) or the log write
    failed. Slicing returns a plain ``list`` and drops the attribute.
    """

    __slots__ = ("event_id",)

    def __init__(self, items: Iterable[SearchResult] = (), event_id: int | None = None) -> None:
        super().__init__(items)
        self.event_id = event_id

    def __repr__(self) -> str:
        return f"SearchResults({list.__repr__(self)}, event_id={self.event_id!r})"


class DocumentInfo(BaseModel):
    """Metadata about an ingested document."""

    model_config = ConfigDict(frozen=True)

    path: str = Field(description="Absolute file path or URL")
    title: str = Field(description="Document title")
    source_type: str = Field(description="Type: pdf, docx, code, url, etc.")
    collection: str = Field(default="default", description="Named collection")
    project: str | None = Field(default=None, description="Project tag from frontmatter")
    layer: str | None = Field(default=None, description="Layer tag from frontmatter")
    tags: str | None = Field(default=None, description="Comma-separated tags from frontmatter")
    chunk_count: int = Field(description="Number of stored chunks")
    char_count: int = Field(description="Total character count")
    added_at: str = Field(description="ISO timestamp of ingestion")
    id: str | None = Field(
        default=None, description="Document id (accepted by supersedes / retire)"
    )
    status: str | None = Field(
        default=None,
        description="Claim status: vigente, sin-fuente, superado, refutado, relato. None if not a claim.",
    )
    source_ref: str | None = Field(default=None, description="Where the claim comes from")
    valid_from: str | None = Field(default=None, description="ISO date from which the claim holds")
    valid_until: str | None = Field(
        default=None, description="ISO date from which the claim no longer holds"
    )
    supersedes: str | None = Field(default=None, description="Document id this claim replaces")


class ChunkInfo(BaseModel):
    """A single chunk retrieved by ID."""

    model_config = ConfigDict(frozen=True)

    chunk_id: int = Field(description="Database row ID of the chunk")
    doc_id: str = Field(description="Parent document hash ID")
    chunk: int = Field(description="Chunk sequence number within document")
    text: str = Field(description="Chunk text content")
    title: str = Field(description="Source document title")
    path: str = Field(description="Source document path")
    collection: str = Field(default="default", description="Document collection")


class IntegrityCheck(BaseModel):
    """Result of one integrity check run by ``VstashStore.integrity_check()``.

    Each check is a small, focused invariant — orphan chunks, FTS index
    out of sync, missing vec_chunks rows, etc.  Together they form a
    battery that ``vstash check`` runs against the database after a
    crash or suspected corruption.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Short identifier for the check")
    description: str = Field(description="Human-readable explanation of what the check verifies")
    passed: bool = Field(description="True if the invariant holds")
    affected_count: int = Field(
        default=0, description="Number of rows / documents that violate the invariant"
    )
    detail: str = Field(default="", description="Free-text detail (sample IDs, error message)")
    repairable: bool = Field(
        default=False,
        description="True if ``integrity_repair()`` knows how to fix this check",
    )


class IntegrityRepair(BaseModel):
    """Result of one repair action attempted by ``VstashStore.integrity_repair()``."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Short identifier of the check that was repaired")
    success: bool = Field(description="True if the repair completed without error")
    affected_count: int = Field(default=0, description="Rows / documents touched by the repair")
    detail: str = Field(default="", description="Free-text detail (action taken, error message)")


class StoreStats(BaseModel):
    """Aggregate statistics about the vstash memory store."""

    model_config = ConfigDict(frozen=True)

    documents: int = Field(description="Total document count")
    chunks: int = Field(description="Total chunk count")
    collections: int = Field(default=0, description="Number of distinct collections")
    db_size_mb: float = Field(description="Database file size in MB")
    db_path: str = Field(description="Absolute path to database file")


# ------------------------------------------------------------------ #
# Miss analysis (#108)                                                #
# ------------------------------------------------------------------ #


class StageVerdict(BaseModel):
    """Outcome of a single chunk at one stage of the search pipeline.

    Used by miss analysis to explain *why* an expected document did
    not appear in the top-k of a query.
    """

    model_config = ConfigDict(frozen=True)

    stage: Literal[
        "vector_search",
        "distance_cutoff",
        "fts_search",
        "adaptive_fallback",
        "rrf_fusion",
        "recency_boost",
        "mmr_dedup",
        "top_k_cutoff",
    ] = Field(description="Pipeline stage being inspected")
    passed: bool = Field(description="Whether the chunk survived this stage")
    rank: int | None = Field(
        default=None, description="0-indexed rank of the chunk at this stage, if applicable"
    )
    score: float | None = Field(
        default=None, description="Numeric score relevant to this stage (distance, RRF, etc.)"
    )
    detail: str = Field(description="Human-readable explanation of what happened")
    counterfactual: str | None = Field(
        default=None,
        description="What would have changed the verdict ('would have passed if X')",
    )


class MissAnalysisActualResult(BaseModel):
    """A chunk that DID appear in the top-k, included for context."""

    model_config = ConfigDict(frozen=True)

    rank: int
    chunk_id: int
    path: str
    title: str
    score: float


class MissAnalysis(BaseModel):
    """Diagnosis of why an expected document did not appear in search results.

    See ``VstashStore.miss_analysis()`` for the full pipeline trace.
    Returned by ``Memory.miss_analysis()`` and the CLI ``--miss`` flag.
    """

    model_config = ConfigDict(frozen=True)

    query: str = Field(description="The search query that was run")
    expected_path: str | None = Field(
        default=None, description="Path of the expected document (if specified by path)"
    )
    expected_chunk_id: int | None = Field(
        default=None,
        description="ID of the specific chunk evaluated (best match within the expected doc)",
    )
    target_resolution: Literal["explicit_id", "only_chunk", "best_of_n"] = Field(
        default="only_chunk",
        description=(
            "How expected_chunk_id was chosen. "
            "'explicit_id' = caller provided it directly. "
            "'only_chunk' = the expected document has exactly one chunk. "
            "'best_of_n' = the document has multiple chunks; we picked the one "
            "closest to the query embedding (may bias trace toward a best case)."
        ),
    )
    total_chunks_in_doc: int = Field(
        default=1,
        ge=1,
        description=(
            "Number of chunks in the expected document. "
            "When > 1 with resolution='best_of_n', the trace reflects only "
            "the single best-matching chunk, not the document as a whole."
        ),
    )
    top_k_requested: int = Field(description="top_k value used for the search")
    appeared_in_results: bool = Field(
        description="True if the expected document IS in the top-k (no miss to analyze)"
    )
    final_rank: int | None = Field(
        default=None,
        description="Final rank of the expected chunk in top-k results, or None if it did not make the cut",
    )
    dropped_at: str | None = Field(
        default=None,
        description="Name of the first pipeline stage where the expected chunk was eliminated",
    )
    stage_verdicts: list[StageVerdict] = Field(
        default_factory=list,
        description="Per-stage trace describing what happened to the expected chunk",
    )
    actual_top_k: list[MissAnalysisActualResult] = Field(
        default_factory=list,
        description="The chunks that DID appear in top-k, for comparison",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable, rule-based suggestions to improve the query",
    )


class ClaimCheck(BaseModel):
    """One statement of an LLM reply, checked against the context the LLM was given."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(description="The claim as it appears in the reply")
    supported: float = Field(description="P(the retrieved context supports it), from the judge")
    flagged: bool = Field(description="supported < [judge] claim_threshold")


class Judgment(BaseModel):
    """What the local judge (``vstash.judge``) read around one ``ask``."""

    model_config = ConfigDict(frozen=True)

    answerable: float = Field(description="P(the retrieved context holds the answer)")
    gated: bool = Field(
        default=False,
        description="True when answerable fell below the gate threshold and the LLM was skipped",
    )
    claims: list[ClaimCheck] = Field(default_factory=list, description="Per-claim support")
    model: str | None = Field(default=None, description="Judge model used")

    @property
    def flagged(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.flagged]

    @property
    def supported_share(self) -> float | None:
        """Share of claims the context supports; None when there were none to check."""
        if not self.claims:
            return None
        return sum(not c.flagged for c in self.claims) / len(self.claims)


class AskResult(BaseModel):
    """Normalized result from a chat backend, returned by ``chat.ask_full()``.

    Surfaces the reasoning channel and token usage that ``ask()`` discards.
    Driven by Merken Phase 2 distillation (gpt-oss-120b -> 7-8B local
    student in ``Q -> reasoning_trace -> A`` shape) but generally useful
    for trace-aware logging or evaluation.

    Field semantics:
      - ``content``: model response text (what ``ask()`` returns).
      - ``reasoning``: hidden CoT when the backend exposes it (Cerebras
        ``message.reasoning`` for gpt-oss-*; Ollama ``message.thinking``
        for qwen3 thinking-mode). ``None`` when absent.
      - ``usage``: ``{prompt_tokens, completion_tokens, total_tokens}``
        when the SDK surfaces it. ``None`` otherwise.
      - ``backend``: resolved concrete backend (``cerebras`` / ``ollama``
        / ``openai``) post local-resolve.
      - ``model``: resolved model name actually called.
    """

    model_config = ConfigDict(frozen=True)

    content: str = Field(description="Model response text")
    reasoning: str | None = Field(
        default=None,
        description="Hidden chain-of-thought when the backend surfaces it",
    )
    usage: dict[str, int] | None = Field(
        default=None,
        description="Token counts (prompt_tokens, completion_tokens, total_tokens)",
    )
    backend: str | None = Field(
        default=None,
        description="Resolved backend ('cerebras' | 'ollama' | 'openai')",
    )
    model: str | None = Field(default=None, description="Resolved model name")
    judgment: Judgment | None = Field(
        default=None,
        description="The local judge's reads ([judge] enabled): answerability gate + per-claim support",
    )

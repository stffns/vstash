"""
embed.py — Embedding backend with ONNX (FastEmbed) and MLX support.

Supports two backends:
  - **onnx** (default): FastEmbed ONNX Runtime, portable across all platforms
  - **mlx**: Apple MLX framework, ~25% faster on Apple Silicon GPUs

Auto mode detects Apple Silicon and picks MLX when available.

Models:
  BAAI/bge-small-en-v1.5         → 384 dims, fastest, great quality/speed ratio
  nomic-ai/nomic-embed-text-v1.5 → 768 dims, higher quality, slower
"""

from __future__ import annotations

import json
import logging
import os
import platform
import threading
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from fastembed import TextEmbedding

_logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Custom encoder plug-in hook (#278)                                   #
# ------------------------------------------------------------------ #


@runtime_checkable
class Encoder(Protocol):
    """Shape a plugged-in encoder must satisfy.

    ``embedding_dim`` lets callers of :func:`get_embedding_dim` discover
    the output size without running the model.  ``encode`` returns a
    matrix of shape ``(len(texts), embedding_dim)``; lists of floats or
    numpy arrays both work.

    SentenceTransformer instances expose
    ``get_sentence_embedding_dimension()`` rather than the
    ``embedding_dim`` attribute this protocol expects, so a small
    adapter is needed::

        from sentence_transformers import SentenceTransformer

        class STEncoder:
            def __init__(self, model: SentenceTransformer) -> None:
                self._m = model
                self.embedding_dim = model.get_sentence_embedding_dimension()

            def encode(self, texts: list[str]):
                return self._m.encode(texts, normalize_embeddings=True)

    PEFT-wrapped ST instances, custom pooling heads, and any other
    ``.encode``-speaking object follow the same shape.  See #278 for
    motivation.
    """

    embedding_dim: int

    def encode(self, texts: list[str]):  # -> list[list[float]] | np.ndarray
        ...


#: Global list of custom encoder resolvers, consulted in registration
#: order.  Each resolver receives a ``model_name`` string and returns
#: an :class:`Encoder` if it handles that name, otherwise ``None`` to
#: defer to the built-in backends.  See :func:`register_encoder_resolver`.
_encoder_resolvers: list[Callable[[str], Encoder | None]] = []
_encoder_resolvers_lock = threading.Lock()


def register_encoder_resolver(resolver: Callable[[str], Encoder | None]) -> None:
    """Register a custom encoder resolver.

    Resolvers are consulted **before** every built-in embedding path
    (daemon delegation, Gemma, HF ONNX, MLX, FastEmbed).  The first
    resolver that returns a non-``None`` encoder wins; its ``encode``
    method is then used for the call.  This lets callers plug in
    LoRA-adapted, locally-fine-tuned, or otherwise-unnamable encoders
    without monkey-patching :func:`embed_texts`.

    Resolvers are process-global.  Callers are responsible for
    registering them before any ingest or search uses the matching
    model name.  Registrations are idempotent by **object identity**
    (``is`` comparison), not value equality: a callable that defines
    ``__eq__`` is still registered distinctly from its peers, which
    matches what resolvers usually are (closures or bound methods).

    Args:
        resolver: Callable taking a ``model_name`` and returning an
            object that satisfies the :class:`Encoder` protocol, or
            ``None`` to defer to the next resolver / built-in.

    See :func:`unregister_encoder_resolver`.
    """
    with _encoder_resolvers_lock:
        if not any(r is resolver for r in _encoder_resolvers):
            _encoder_resolvers.append(resolver)


def unregister_encoder_resolver(resolver: Callable[[str], Encoder | None]) -> None:
    """Remove a previously-registered resolver.

    Identity-based match: removes the entry ``r`` where ``r is resolver``.
    No-op if the resolver was never registered.  Primarily useful in
    tests that want process-level hygiene between cases.
    """
    with _encoder_resolvers_lock:
        for i, r in enumerate(_encoder_resolvers):
            if r is resolver:
                del _encoder_resolvers[i]
                return


def _resolve_custom_encoder(model_name: str) -> Encoder | None:
    """Walk the resolver list and return the first valid encoder that
    claims ``model_name``.

    Never raises -- a resolver that throws is logged and treated as
    ``None`` so one bad resolver does not brick the others.  A resolver
    that returns something that does not satisfy the :class:`Encoder`
    protocol (missing ``encode`` or ``embedding_dim``) is also logged
    and skipped, so a malformed encoder does not surface as a
    hard-to-trace ``AttributeError`` deep in the embedding call.
    """
    # Snapshot under the lock so concurrent (un)register does not mutate
    # the list mid-iteration; but call the resolver callbacks outside
    # the lock to avoid holding it across user code.
    with _encoder_resolvers_lock:
        snapshot = list(_encoder_resolvers)
    for resolver in snapshot:
        try:
            encoder = resolver(model_name)
        except Exception:
            _logger.exception(
                "custom encoder resolver %r raised for model_name=%r; skipping",
                resolver,
                model_name,
            )
            continue
        if encoder is None:
            continue
        if not isinstance(encoder, Encoder):
            _logger.warning(
                "custom encoder resolver %r returned %r for model_name=%r, "
                "which does not satisfy the Encoder protocol (needs "
                "``embedding_dim`` and ``encode``); skipping",
                resolver,
                encoder,
                model_name,
            )
            continue
        return encoder
    return None


def _embed_via_custom(texts: list[str], encoder: Encoder) -> list[list[float]]:
    """Run a custom encoder and normalise its output to ``list[list[float]]``.

    Accepts numpy arrays, nested lists, or any object with ``tolist``.
    Validates shape: raises :class:`ValueError` if the returned batch
    has the wrong row count, a row is not a sequence, or a vector has
    the wrong dimension -- malformed custom encoders surface with an
    actionable message instead of cascading into an obscure sqlite-vec
    shape error or a bare ``TypeError`` from ``map(float, scalar)``.

    ``.tolist()`` on a numpy float array already returns Python floats,
    so we skip the ``map(float, ...)`` pass on that hot path and only
    coerce on the untyped-nested-list branch.
    """
    vecs = encoder.encode(texts)
    tolist = getattr(vecs, "tolist", None)
    if tolist is not None:
        # numpy array -> list[list[float]] with Python floats already.
        # No per-row coercion needed.
        normalized = tolist()
        needs_float_coerce = False
    else:
        # Untyped nested iterable -- materialize without per-row
        # coercion so the shape-validation loop below can raise a
        # clear ``ValueError`` before any ``map(float, scalar)`` blows
        # up as a bare ``TypeError`` on a flat 1-D output.
        normalized = list(vecs)
        needs_float_coerce = True

    if len(normalized) != len(texts):
        raise ValueError(
            f"Custom encoder returned {len(normalized)} vectors for {len(texts)} texts"
        )
    expected_dim = int(encoder.embedding_dim)
    for i, v in enumerate(normalized):
        try:
            row_dim = len(v)
        except TypeError as e:
            # ``len()`` on a scalar raises ``TypeError``; this happens
            # when an encoder returns a 1-D list of floats (``[0.1,
            # 0.2, 0.3]``) whose length happens to equal ``len(texts)``
            # but which is actually a single flattened vector.  Re-raise
            # as the ``ValueError`` the caller catches alongside every
            # other shape-validation failure.
            raise ValueError(
                f"Custom encoder returned non-sequence vector at index {i}: "
                f"{type(v).__name__}; expected a sequence of dimension {expected_dim}"
            ) from e
        if row_dim != expected_dim:
            raise ValueError(
                f"Custom encoder returned vector at index {i} with "
                f"dimension {row_dim}; expected {expected_dim}"
            )
        if needs_float_coerce:
            try:
                normalized[i] = list(map(float, v))
            except (TypeError, ValueError) as e:
                raise ValueError(f"Custom encoder returned non-numeric element at index {i}") from e
    return normalized


# ------------------------------------------------------------------ #
# Model registry                                                       #
# ------------------------------------------------------------------ #

KNOWN_DIMS: dict[str, int] = {
    # English-only models
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "nomic-ai/nomic-embed-text-v1.5": 768,
    # RRF-tuned: BGE-small fine-tuned with hybrid retrieval disagreement signal.
    # v3 (2026-04-19): H-R9 winning config, temperature=0.5 + total_triples=60000.
    # +5.35% macro NDCG@10 on SciFact+NFCorpus+FiQA vs base bge-small.
    # v2: MNRL + explicit hard negatives. +7.4% SciFact, +19.5% NFCorpus vs base.
    # Loaded via SentenceTransformer (v3) / custom HF ONNX backend (v1/v2).
    # Use via ``vstash reindex --model Stffens/bge-small-rrf-v3``.
    "Stffens/bge-small-rrf-v4": 384,
    "Stffens/bge-small-rrf-v3": 384,
    "Stffens/bge-small-rrf-v2": 384,
    "Stffens/bge-small-rrf-lme-v1": 384,
    "stffens/bge-small-rrf-v1": 384,  # legacy v1
    # Multilingual models (FastEmbed-supported)
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "intfloat/multilingual-e5-large": 1024,
    # EmbeddingGemma (Google, ONNX via onnx-community)
    # +7.4% NDCG vs BGE-small on SciFact, 100+ languages
    "embeddinggemma-300m": 768,
    # Jina v5 text nano, retrieval adapter (239M, multilingual, CC BY-NC 4.0).
    # Asymmetric: queries and documents get different prefixes.
    "jinaai/jina-embeddings-v5-text-nano-retrieval": 768,
    # LightOn mDenseOn (307M, Apache 2.0): en, es, fr, de, it, pt, sv, no, ar.
    # Asymmetric prefixes, like Jina v5. ONNX weights are exported locally.
    "lightonai/mDenseOn": 768,
    # bekko-embedding a25m (123M, 25M of them used per text; MIT): 100+ languages.
    "hotchpotch/bekko-embedding-v1-a25m": 384,
}

# EmbeddingGemma ONNX config
_GEMMA_ONNX_REPO = "onnx-community/embeddinggemma-300m-ONNX"
_GEMMA_ONNX_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"
_GEMMA_MAX_TOKENS = 2048

# Mapping from standard model names to MLX community variants
_MLX_MODEL_MAP: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "mlx-community/bge-small-en-v1.5-bf16",
    "BAAI/bge-base-en-v1.5": "mlx-community/bge-base-en-v1.5-bf16",
    "BAAI/bge-large-en-v1.5": "mlx-community/bge-large-en-v1.5-bf16",
    "intfloat/multilingual-e5-large": "mlx-community/multilingual-e5-large-bf16",
}

BackendType = Literal["onnx", "mlx", "auto"]


def get_embedding_dim(model_name: str) -> int:
    """Get the embedding dimensionality for a known model.

    Custom encoders registered via :func:`register_encoder_resolver`
    are consulted first -- their ``embedding_dim`` attribute is
    authoritative for names they handle.  Built-in FastEmbed models
    fall back to :data:`KNOWN_DIMS`.

    Args:
        model_name: Model identifier (FastEmbed name or a custom name
            handled by a registered resolver).

    Returns:
        Embedding dimension.

    Raises:
        ValueError: If the model is not in the known registry and no
            registered resolver claims the name.
    """
    custom = _resolve_custom_encoder(model_name)
    if custom is not None:
        return int(custom.embedding_dim)
    dim = KNOWN_DIMS.get(model_name)
    if dim is None:
        raise ValueError(
            f"Unknown embedding model: '{model_name}'. "
            f"Known models: {', '.join(sorted(KNOWN_DIMS))}. "
            "Add it to KNOWN_DIMS in embed.py with its dimension, or "
            "register a custom resolver via register_encoder_resolver()."
        )
    return dim


def _is_apple_silicon() -> bool:
    """Detect if running on Apple Silicon (arm64 macOS)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _mlx_available() -> bool:
    """Check if MLX framework is installed."""
    try:
        import mlx  # noqa: F401
        import mlx_embeddings  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_backend(backend: BackendType) -> Literal["onnx", "mlx"]:
    """Resolve 'auto' to a concrete backend.

    Args:
        backend: Requested backend — 'onnx', 'mlx', or 'auto'.

    Returns:
        Concrete backend name.
    """
    if backend == "auto":
        if _is_apple_silicon() and _mlx_available():
            return "mlx"
        return "onnx"
    return backend


# ------------------------------------------------------------------ #
# ONNX backend (FastEmbed)                                             #
# ------------------------------------------------------------------ #

_onnx_cache: dict[str, TextEmbedding] = {}
_onnx_lock = threading.Lock()


def _get_onnx_model(model_name: str) -> TextEmbedding:
    """Get or lazily initialize a FastEmbed ONNX model.

    Args:
        model_name: FastEmbed model identifier.

    Returns:
        Cached TextEmbedding instance.
    """
    if model_name not in _onnx_cache:
        with _onnx_lock:
            if model_name not in _onnx_cache:
                from fastembed import TextEmbedding

                _onnx_cache[model_name] = TextEmbedding(model_name=model_name)
    return _onnx_cache[model_name]


def _embed_onnx(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed texts using ONNX backend."""
    model = _get_onnx_model(model_name)
    return [emb.tolist() for emb in model.embed(texts)]


def _query_onnx(text: str, model_name: str) -> list[float]:
    """Embed a single query using ONNX backend."""
    model = _get_onnx_model(model_name)
    if hasattr(model, "query_embed"):
        return next(model.query_embed([text])).tolist()
    return next(model.embed([text])).tolist()


def _warmup_onnx(model_name: str) -> None:
    """Pre-load ONNX model."""
    model = _get_onnx_model(model_name)
    list(model.embed(["warmup"]))


# ------------------------------------------------------------------ #
# EmbeddingGemma backend (ONNX Runtime direct)                        #
# ------------------------------------------------------------------ #


def _local_model_dir(repo: str, revision: str) -> str:
    """Directory for a pinned model download (``VSTASH_MODELS_DIR`` overrides the root)."""
    root = os.getenv("VSTASH_MODELS_DIR") or os.path.join(
        os.path.expanduser("~"), ".vstash", "models"
    )
    return os.path.join(root, repo.replace("/", "--") + "@" + revision[:12])


def _download_pinned(repo: str, revision: str, filenames: tuple[str, ...]) -> str:
    """Download ``filenames`` of ``repo@revision`` as real files; return the directory.

    ONNX exports above 2 GB keep their weights in ``model.onnx_data``.
    onnxruntime >= 1.31 validates that external data resolves inside the
    model's directory, and the HF cache layout (``snapshots/`` symlinks into
    ``blobs/``) fails that check: ``hf_hub_download`` without ``local_dir``
    yields a session error ("External data path escapes model directory").
    ``local_dir`` materialises real files side by side.
    """
    from huggingface_hub import hf_hub_download

    local_dir = _local_model_dir(repo, revision)
    for filename in filenames:
        hf_hub_download(repo, filename, revision=revision, local_dir=local_dir)
    return local_dir


_gemma_session: object | None = None
_gemma_tokenizer: object | None = None
_gemma_lock = threading.Lock()


def _is_gemma_model(model_name: str) -> bool:
    """Check if the model name refers to EmbeddingGemma."""
    return "embeddinggemma" in model_name.lower().replace("-", "").replace("_", "")


def _init_gemma() -> tuple:
    """Lazily initialize EmbeddingGemma ONNX session and tokenizer."""
    global _gemma_session, _gemma_tokenizer
    if _gemma_session is None:
        with _gemma_lock:
            if _gemma_session is None:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                local_dir = _download_pinned(
                    _GEMMA_ONNX_REPO,
                    _GEMMA_ONNX_REVISION,
                    ("onnx/model.onnx", "onnx/model.onnx_data", "tokenizer.json"),
                )
                _gemma_session = ort.InferenceSession(os.path.join(local_dir, "onnx", "model.onnx"))
                _gemma_tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
                _gemma_tokenizer.enable_truncation(max_length=_GEMMA_MAX_TOKENS)
    return _gemma_session, _gemma_tokenizer


def _embed_gemma_one(text: str) -> list[float]:
    """Embed a single text with EmbeddingGemma."""
    import numpy as np

    session, tokenizer = _init_gemma()
    encoding = tokenizer.encode(text)
    input_ids = np.array([encoding.ids[:_GEMMA_MAX_TOKENS]], dtype=np.int64)
    attention_mask = np.array([encoding.attention_mask[:_GEMMA_MAX_TOKENS]], dtype=np.int64)
    outputs = session.run(
        ["sentence_embedding"],
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )
    emb = outputs[0]
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return emb[0].tolist()


_GEMMA_BATCH_SIZE = 16


def _embed_gemma(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed a batch of texts with EmbeddingGemma using batched inference."""
    import numpy as np

    if not texts:
        return []

    session, tokenizer = _init_gemma()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), _GEMMA_BATCH_SIZE):
        batch = texts[i : i + _GEMMA_BATCH_SIZE]
        encodings = tokenizer.encode_batch(batch)
        # Pad to max length in this batch
        max_len = max(len(e.ids) for e in encodings)
        batch_ids = np.array(
            [e.ids[:max_len] + [0] * (max_len - len(e.ids)) for e in encodings],
            dtype=np.int64,
        )
        batch_mask = np.array(
            [
                e.attention_mask[:max_len] + [0] * (max_len - len(e.attention_mask))
                for e in encodings
            ],
            dtype=np.int64,
        )
        outputs = session.run(
            ["sentence_embedding"],
            {"input_ids": batch_ids, "attention_mask": batch_mask},
        )
        embs = outputs[0]
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-9)
        embs = embs / norms
        all_embeddings.extend(embs.tolist())

    return all_embeddings


def _query_gemma(text: str, model_name: str) -> list[float]:
    """Embed a single query with EmbeddingGemma."""
    return _embed_gemma_one(text)


def _warmup_gemma(model_name: str) -> None:
    """Pre-load EmbeddingGemma ONNX model."""
    _embed_gemma_one("warmup")


# ------------------------------------------------------------------ #
# Jina v5 text backend (ONNX Runtime direct, asymmetric prompts)       #
# ------------------------------------------------------------------ #
#
# jina-embeddings-v5-text-*-retrieval is asymmetric: a query is embedded
# as "Query: <text>" and a passage as "Document: <text>" (the model's
# sentence-transformers prompts). Dropping the prefixes, as a single
# ``Encoder.encode`` resolver would, costs retrieval quality, which is
# why this is a built-in backend rather than a resolver recipe.
#
# Loaded with onnxruntime + tokenizers (no torch, no trust_remote_code:
# the repo's EuroBERT modelling code is only needed by the PyTorch path).
# Files are pinned to a revision and fetched by :func:`_download_pinned`
# (real files, not HF-cache symlinks, which onnxruntime >= 1.31 rejects
# for external data).
#
# The exported graph does not honour ``attention_mask`` for padding --
# a padded row embeds differently from the same text alone (measured
# max abs diff ~0.5 with right or left padding) -- so batches only ever
# group texts of identical token length, never pad.
#
# The fp32 export is used: on Apple Silicon CPU it beat the int8
# ``model_quantized`` export at every length measured (8.5 vs 37 ms at
# 33 tokens, 93 vs 120 ms at 703), with cosine >= 0.997 between them.

#: model name -> pinned HF revision.
_JINA_V5_MODELS: dict[str, str] = {
    "jinaai/jina-embeddings-v5-text-nano-retrieval": "ac5d898c8d382b17167c33e5c8af644a3519b47d",
}
_JINA_V5_QUERY_PREFIX = "Query: "
_JINA_V5_DOCUMENT_PREFIX = "Document: "
_JINA_V5_MAX_TOKENS = 8192
_JINA_V5_ONNX_FILE = "onnx/model.onnx"
_JINA_V5_FILES = ("tokenizer.json", _JINA_V5_ONNX_FILE, _JINA_V5_ONNX_FILE + "_data")
_JINA_V5_BATCH_SIZE = 16

_jina_v5_cache: dict[str, tuple] = {}
_jina_v5_lock = threading.Lock()


def _is_jina_v5_model(model_name: str) -> bool:
    """Check if the model name is a supported Jina v5 text model."""
    return model_name in _JINA_V5_MODELS


def _init_jina_v5(model_name: str) -> tuple:
    """Lazily download (pinned revision) and load the ONNX session + tokenizer."""
    cached = _jina_v5_cache.get(model_name)
    if cached is not None:
        return cached
    with _jina_v5_lock:
        cached = _jina_v5_cache.get(model_name)
        if cached is not None:
            return cached
        import onnxruntime as ort
        from tokenizers import Tokenizer

        local_dir = _download_pinned(model_name, _JINA_V5_MODELS[model_name], _JINA_V5_FILES)
        session = ort.InferenceSession(
            os.path.join(local_dir, _JINA_V5_ONNX_FILE), providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
        tokenizer.enable_truncation(max_length=_JINA_V5_MAX_TOKENS)
        tokenizer.no_padding()
        _jina_v5_cache[model_name] = (session, tokenizer)
        return session, tokenizer


def _embed_jina_v5(texts: list[str], model_name: str, prefix: str) -> list[list[float]]:
    """Embed ``texts`` with ``prefix`` prepended, batching only equal-length inputs."""
    import numpy as np

    if not texts:
        return []
    session, tokenizer = _init_jina_v5(model_name)
    encodings = tokenizer.encode_batch([prefix + t for t in texts])

    by_length: dict[int, list[int]] = {}
    for idx, enc in enumerate(encodings):
        by_length.setdefault(len(enc.ids), []).append(idx)

    out: list[list[float] | None] = [None] * len(texts)
    for indices in by_length.values():
        for start in range(0, len(indices), _JINA_V5_BATCH_SIZE):
            group = indices[start : start + _JINA_V5_BATCH_SIZE]
            ids = np.array([encodings[i].ids for i in group], dtype=np.int64)
            (embs,) = session.run(
                ["sentence_embedding"],
                {"input_ids": ids, "attention_mask": np.ones_like(ids)},
            )
            norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-9)
            for i, vec in zip(group, (embs / norms).tolist(), strict=True):
                out[i] = vec
    return out  # type: ignore[return-value]


def _jina_v5_batch(texts: list[str], model_name: str, _backend: BackendType) -> list[list[float]]:
    return _embed_jina_v5(texts, model_name, _JINA_V5_DOCUMENT_PREFIX)


def _jina_v5_query(text: str, model_name: str, _backend: BackendType) -> list[float]:
    return _embed_jina_v5([text], model_name, _JINA_V5_QUERY_PREFIX)[0]


def _jina_v5_warmup(model_name: str, _backend: BackendType) -> None:
    _jina_v5_query("warmup", model_name, _backend)


# ------------------------------------------------------------------ #
# mDenseOn backend (ONNX Runtime direct, asymmetric prompts)           #
# ------------------------------------------------------------------ #
#
# lightonai/mDenseOn embeds a query as "query: <text>" and a passage as
# "document: <text>", so it needs its own backend for the same reason as
# Jina v5. Two differences:
#
# * LightOn publishes PyTorch weights only. The ONNX file comes from
#   ``experiments/export_mdenseon_onnx.py`` (cosine >= 0.99999 against the
#   original), which writes to the directory this backend reads.
# * The graph honours ``attention_mask``, so texts of different length can
#   share a padded batch. They are sorted by length first, and a batch is
#   capped by padded tokens: attention memory grows with length squared.

_MDENSEON_MODEL = "lightonai/mDenseOn"
_MDENSEON_REVISION = "a5fdb000f7a21da96c3bddde3a782ef777316df3"
_MDENSEON_QUERY_PREFIX = "query: "
_MDENSEON_DOCUMENT_PREFIX = "document: "
_MDENSEON_MAX_TOKENS = 8192
_MDENSEON_BATCH_SIZE = 16
_MDENSEON_BATCH_TOKENS = 8192
_MDENSEON_EXPORT_SCRIPT = (
    "https://raw.githubusercontent.com/stffns/vstash/main/experiments/export_mdenseon_onnx.py"
)

_mdenseon_cache: tuple | None = None
_mdenseon_lock = threading.Lock()


def _is_mdenseon_model(model_name: str) -> bool:
    """Check if the model name is LightOn's mDenseOn."""
    return model_name == _MDENSEON_MODEL


def _init_mdenseon() -> tuple:
    """Lazily load the locally exported ONNX session + tokenizer."""
    global _mdenseon_cache
    if _mdenseon_cache is not None:
        return _mdenseon_cache
    with _mdenseon_lock:
        if _mdenseon_cache is not None:
            return _mdenseon_cache
        local_dir = _local_model_dir(_MDENSEON_MODEL, _MDENSEON_REVISION)
        onnx_path = os.path.join(local_dir, "onnx", "model.onnx")
        tokenizer_path = os.path.join(local_dir, "tokenizer.json")
        needed = (onnx_path, onnx_path + "_data", tokenizer_path)
        if not all(os.path.isfile(p) for p in needed):
            raise FileNotFoundError(
                f"{_MDENSEON_MODEL} has no published ONNX weights and none were found in "
                f"{local_dir}. Export them once (downloads 1.2 GB) with:\n"
                f"  uv run {_MDENSEON_EXPORT_SCRIPT} export"
            )
        import onnxruntime as ort
        from tokenizers import Tokenizer

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=_MDENSEON_MAX_TOKENS)
        tokenizer.no_padding()
        _mdenseon_cache = (session, tokenizer)
        return _mdenseon_cache


def _length_batches(lengths: list[int], max_rows: int, max_tokens: int) -> list[list[int]]:
    """Group text indices into batches of similar length, capped by padded size.

    Longest first, so the first text of a batch sets its padded width.
    """
    batches: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if batches:
            size = len(batches[-1]) + 1
            if size <= max_rows and size * lengths[batches[-1][0]] <= max_tokens:
                batches[-1].append(i)
                continue
        batches.append([i])
    return batches


def _padded_batches(
    ids: list[list[int]], max_rows: int, max_tokens: int
) -> Iterator[tuple[list[int], dict[str, np.ndarray]]]:
    """Text indices and padded ONNX inputs of each batch of :func:`_length_batches`."""
    import numpy as np

    for batch in _length_batches([len(i) for i in ids], max_rows, max_tokens):
        input_ids = np.zeros((len(batch), len(ids[batch[0]])), dtype=np.int64)
        mask = np.zeros_like(input_ids)
        for row, i in enumerate(batch):
            input_ids[row, : len(ids[i])] = ids[i]
            mask[row, : len(ids[i])] = 1
        yield batch, {"input_ids": input_ids, "attention_mask": mask}


def _embed_mdenseon(texts: list[str], prefix: str) -> list[list[float]]:
    """Embed ``texts`` with ``prefix`` prepended; output follows the input order."""
    if not texts:
        return []
    session, tokenizer = _init_mdenseon()
    ids = [enc.ids for enc in tokenizer.encode_batch([prefix + t for t in texts])]

    out: list[list[float]] = [[] for _ in texts]
    for batch, feeds in _padded_batches(ids, _MDENSEON_BATCH_SIZE, _MDENSEON_BATCH_TOKENS):
        (embs,) = session.run(["sentence_embedding"], feeds)
        for i, vec in zip(batch, embs.tolist(), strict=True):
            out[i] = vec
    return out


def _mdenseon_batch(texts: list[str], _model: str, _backend: BackendType) -> list[list[float]]:
    return _embed_mdenseon(texts, _MDENSEON_DOCUMENT_PREFIX)


def _mdenseon_query(text: str, _model: str, _backend: BackendType) -> list[float]:
    return _embed_mdenseon([text], _MDENSEON_QUERY_PREFIX)[0]


def _mdenseon_warmup(_model: str, _backend: BackendType) -> None:
    _embed_mdenseon(["warmup"], _MDENSEON_QUERY_PREFIX)


# ------------------------------------------------------------------ #
# bekko-embedding backend (ONNX Runtime direct)                        #
# ------------------------------------------------------------------ #
#
# hotchpotch/bekko-embedding-v1-a25m publishes its own ONNX graph, which
# returns token vectors: the text vector is their mean, normalized. No
# prefixes, so queries and passages are embedded the same way.

_BEKKO_MODEL = "hotchpotch/bekko-embedding-v1-a25m"
_BEKKO_REVISION = "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c"
_BEKKO_ONNX_FILE = "onnx/model.onnx"
_BEKKO_MAX_TOKENS = 8192
_BEKKO_BATCH_SIZE = 16
_BEKKO_BATCH_TOKENS = 8192

_bekko_cache: tuple | None = None
_bekko_lock = threading.Lock()


def _is_bekko_model(model_name: str) -> bool:
    """Check if the model name is bekko-embedding a25m."""
    return model_name == _BEKKO_MODEL


def _init_bekko() -> tuple:
    """Lazily download (pinned revision, 235 MB) and load the session + tokenizer."""
    global _bekko_cache
    if _bekko_cache is not None:
        return _bekko_cache
    with _bekko_lock:
        if _bekko_cache is not None:
            return _bekko_cache
        import onnxruntime as ort
        from tokenizers import Tokenizer

        local_dir = _download_pinned(
            _BEKKO_MODEL, _BEKKO_REVISION, ("tokenizer.json", _BEKKO_ONNX_FILE)
        )
        session = ort.InferenceSession(
            os.path.join(local_dir, _BEKKO_ONNX_FILE), providers=["CPUExecutionProvider"]
        )
        tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
        tokenizer.enable_truncation(max_length=_BEKKO_MAX_TOKENS)
        tokenizer.no_padding()
        _bekko_cache = (session, tokenizer)
        return _bekko_cache


def _bekko_batch(texts: list[str], _model: str, _backend: BackendType) -> list[list[float]]:
    """Embed ``texts``; output follows the input order."""
    import numpy as np

    if not texts:
        return []
    session, tokenizer = _init_bekko()
    ids = [enc.ids for enc in tokenizer.encode_batch(texts)]

    out: list[list[float]] = [[] for _ in texts]
    for batch, feeds in _padded_batches(ids, _BEKKO_BATCH_SIZE, _BEKKO_BATCH_TOKENS):
        (tokens,) = session.run(["last_hidden_state"], feeds)
        # The norm divides out the token count, so the masked sum gives the mean's direction.
        embs = (tokens * feeds["attention_mask"][..., None]).sum(axis=1)
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-9)
        for i, vec in zip(batch, embs.tolist(), strict=True):
            out[i] = vec
    return out


def _bekko_query(text: str, model_name: str, backend: BackendType) -> list[float]:
    return _bekko_batch([text], model_name, backend)[0]


def _bekko_warmup(model_name: str, backend: BackendType) -> None:
    _bekko_batch(["warmup"], model_name, backend)


# ------------------------------------------------------------------ #
# Custom HuggingFace ONNX backend (for models not in FastEmbed)        #
# ------------------------------------------------------------------ #

# Models that ship an onnx/ folder on HuggingFace but are not in
# FastEmbed's whitelist. Loaded via onnxruntime + tokenizers directly.
_HF_ONNX_MODELS: set[str] = {
    "stffens/bge-small-rrf-v1",
    "Stffens/bge-small-rrf-v2",
}

_hf_onnx_cache: dict[str, tuple] = {}  # model_name -> (session, tokenizer, max_len)
_hf_onnx_lock = threading.Lock()
_hf_st_cache: dict[str, object] = {}  # model_name -> SentenceTransformer
_hf_st_lock = threading.Lock()
# Models whose ONNX init has failed in this process.  Deliberately
# unlocked: ``set.__contains__`` and ``set.add`` are atomic under the
# GIL, and a real guard against duplicate slow-path init attempts
# would have to span the ``_init_hf_onnx`` call itself -- which would
# serialize every fallback embed through a single mutex.  The check-
# then-add race across threads is observably benign (worst case: two
# threads both fail to init the same model before either writes the
# marker; each independently falls back to sentence-transformers for
# that call, then subsequent calls see the marker).
_hf_onnx_unavailable: set[str] = set()


def _is_hf_onnx_model(model_name: str) -> bool:
    """Check if this model should use the custom HF ONNX backend."""
    return model_name in _HF_ONNX_MODELS


def _init_hf_onnx(model_name: str) -> tuple:
    """Lazily initialize a custom HF ONNX model."""
    if model_name not in _hf_onnx_cache:
        with _hf_onnx_lock:
            if model_name not in _hf_onnx_cache:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer

                # Try onnx/ subfolder first, then root (varies by repo layout)
                from huggingface_hub.errors import EntryNotFoundError

                try:
                    model_path = hf_hub_download(model_name, "onnx/model.onnx")
                    onnx_prefix = "onnx/"
                except (EntryNotFoundError, OSError):
                    model_path = hf_hub_download(model_name, "model.onnx")
                    onnx_prefix = ""
                # Large ONNX exports store weights in an external data file
                # (`model.onnx.data` with a dot, or `model.onnx_data` with
                # an underscore depending on the exporter version). ONNX
                # Runtime expects that file to sit next to the .onnx. Fetch
                # it alongside; best-effort, not all models have it.
                for data_name in (
                    f"{onnx_prefix}model.onnx.data",
                    f"{onnx_prefix}model.onnx_data",
                ):
                    try:
                        hf_hub_download(model_name, data_name)
                        break
                    except (EntryNotFoundError, OSError):
                        continue
                try:
                    tokenizer_path = hf_hub_download(model_name, "onnx/tokenizer.json")
                except (EntryNotFoundError, OSError):
                    tokenizer_path = hf_hub_download(model_name, "tokenizer.json")
                session = ort.InferenceSession(model_path)
                tokenizer = Tokenizer.from_file(tokenizer_path)
                tokenizer.enable_truncation(max_length=512)
                _hf_onnx_cache[model_name] = (session, tokenizer, 512)
    return _hf_onnx_cache[model_name]


def _init_hf_st(model_name: str):
    """Lazily load a SentenceTransformer for an HF model. Used as the
    fallback path when the ONNX export is broken (missing external data
    file) or when sentence-transformers is the only published format."""
    if model_name not in _hf_st_cache:
        with _hf_st_lock:
            if model_name not in _hf_st_cache:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:
                    raise ImportError(
                        f"Cannot load {model_name}: ONNX init failed AND "
                        "sentence-transformers is not installed. Install with: "
                        "pip install 'sentence-transformers>=3' torch 'accelerate>=1.1.0'"
                    ) from exc
                _logger.info("Loading %s via SentenceTransformer fallback", model_name)
                _hf_st_cache[model_name] = SentenceTransformer(model_name)
    return _hf_st_cache[model_name]


def _embed_hf_st(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed texts via the SentenceTransformer fallback path."""
    if not texts:
        return []
    model = _init_hf_st(model_name)
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vecs]


def _hf_onnx_failure_is_permanent(exc: BaseException) -> bool:
    """Classify an ``_init_hf_onnx`` failure as structural or transient.

    Only structural failures (the repo genuinely lacks the artifact, or
    the downloaded export itself is broken -- e.g. a ``model.onnx`` stub
    whose external data file was never uploaded) may mark the model in
    ``_hf_onnx_unavailable`` for the rest of the process.  Network-ish
    failures (offline with a cold cache, connection reset, HTTP 5xx)
    must NOT: the next call retries ONNX once the network recovers
    instead of silently paying the SentenceTransformer path forever.
    """
    try:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except ImportError:
        return True
    # Offline / cold-cache miss subclasses EntryNotFoundError but is the
    # canonical *transient* case -- test it first.
    if isinstance(exc, LocalEntryNotFoundError):
        return False
    # These subclass HfHubHTTPError (and through requests, OSError), so
    # they must be classified BEFORE the broad OSError bucket below: a
    # repo/revision/entry that doesn't resolve won't fix itself by
    # retrying, and neither will gated access (GatedRepoError
    # subclasses RepositoryNotFoundError).
    if isinstance(exc, (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)):
        return True
    # requests' ConnectionError / Timeout / HTTPError all subclass
    # OSError, as does anything filesystem-transient.  The permanent
    # HTTP cases (missing repo/entry, gated) were caught above.
    # Anything else came from constructing the session/tokenizer out of
    # already-downloaded files: structural.
    return not isinstance(exc, OSError)


def _embed_hf_onnx(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed texts using a custom HF ONNX model with mean pooling.

    Falls back to ``_embed_hf_st`` if the ONNX init fails for this model
    (e.g., the HF repo publishes a stub ``model.onnx`` whose external
    ``.data`` file was never uploaded).
    """
    import numpy as np

    if not texts:
        return []

    if model_name in _hf_onnx_unavailable:
        return _embed_hf_st(texts, model_name)

    try:
        session, tokenizer, max_len = _init_hf_onnx(model_name)
    except Exception as exc:  # includes onnxruntime RuntimeException
        permanent = _hf_onnx_failure_is_permanent(exc)
        _logger.warning(
            "HF ONNX init failed for %s (%s); falling back to sentence-transformers%s.",
            model_name,
            exc.__class__.__name__,
            " for this process" if permanent else "; will retry ONNX on the next call",
        )
        if permanent:
            _hf_onnx_unavailable.add(model_name)
        return _embed_hf_st(texts, model_name)
    all_embeddings: list[list[float]] = []
    batch_size = 32

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encodings = tokenizer.encode_batch(batch)
        seq_len = min(max(len(e.ids) for e in encodings), max_len)
        input_ids = np.array(
            [e.ids[:seq_len] + [0] * (seq_len - min(len(e.ids), seq_len)) for e in encodings],
            dtype=np.int64,
        )
        attention_mask = np.array(
            [
                e.attention_mask[:seq_len] + [0] * (seq_len - min(len(e.attention_mask), seq_len))
                for e in encodings
            ],
            dtype=np.int64,
        )
        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        # Some ONNX exports include token_type_ids, others don't
        input_names = {inp.name for inp in session.get_inputs()}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = session.run(None, feed)
        # Mean pooling over token embeddings (output 0 is last_hidden_state)
        hidden = outputs[0]  # (batch, seq_len, dim)
        mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
        summed = (hidden * mask_expanded).sum(axis=1)
        counts = mask_expanded.sum(axis=1).clip(min=1e-9)
        embs = summed / counts
        # L2 normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-9)
        embs = embs / norms
        all_embeddings.extend(embs.tolist())

    return all_embeddings


def _query_hf_onnx(text: str, model_name: str) -> list[float]:
    """Embed a single query with a custom HF ONNX model."""
    return _embed_hf_onnx([text], model_name)[0]


def _warmup_hf_onnx(model_name: str) -> None:
    """Pre-load a custom HF ONNX model."""
    _embed_hf_onnx(["warmup"], model_name)


# ------------------------------------------------------------------ #
# MLX backend (Apple Silicon GPU)                                      #
# ------------------------------------------------------------------ #

_mlx_cache: dict[str, tuple] = {}  # (model, tokenizer)
_mlx_lock = threading.Lock()


def _get_mlx_model(model_name: str) -> tuple:
    """Get or lazily initialize an MLX model.

    Args:
        model_name: Standard model identifier (mapped to MLX variant).

    Returns:
        Tuple of (model, tokenizer).
    """
    if model_name not in _mlx_cache:
        with _mlx_lock:
            if model_name not in _mlx_cache:
                from mlx_embeddings.utils import load

                mlx_name = _MLX_MODEL_MAP.get(model_name, model_name)
                _mlx_cache[model_name] = load(mlx_name)
    return _mlx_cache[model_name]


def _embed_mlx(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed texts using MLX backend (Apple Silicon GPU)."""
    import mlx.core as mx
    import numpy as np

    model, tokenizer = _get_mlx_model(model_name)
    tok = tokenizer._tokenizer if hasattr(tokenizer, "_tokenizer") else tokenizer
    encoded = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="np")

    input_ids = mx.array(encoded["input_ids"])
    attention_mask = mx.array(encoded["attention_mask"])
    token_type_ids = mx.array(encoded.get("token_type_ids", np.zeros_like(encoded["input_ids"])))

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
    )

    # Mean pooling over token embeddings
    last_hidden = output.last_hidden_state
    mask_expanded = mx.expand_dims(attention_mask, axis=-1)
    sum_embeddings = mx.sum(last_hidden * mask_expanded, axis=1)
    sum_mask = mx.sum(mask_expanded, axis=1)
    embeddings = sum_embeddings / mx.maximum(sum_mask, mx.array(1e-9))

    # L2 normalize
    norms = mx.sqrt(mx.sum(embeddings * embeddings, axis=1, keepdims=True))
    embeddings = embeddings / mx.maximum(norms, mx.array(1e-9))
    mx.eval(embeddings)

    return [row.tolist() for row in np.array(embeddings)]


def _query_mlx(text: str, model_name: str) -> list[float]:
    """Embed a single query using MLX backend."""
    return _embed_mlx([text], model_name)[0]


def _warmup_mlx(model_name: str) -> None:
    """Pre-load MLX model and JIT-compile GPU kernels.

    Runs multiple passes with varying sequence lengths so the MLX
    JIT compiler has cached all common kernel shapes before the
    first real query.
    """
    _embed_mlx(["warmup"], model_name)
    _embed_mlx(["This is a longer warmup sentence to trigger JIT for varied lengths."], model_name)
    _embed_mlx(["short", "another sentence of medium length for the JIT pass"], model_name)


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #

# Active backend — set once by warmup() or first call
_active_backend: Literal["onnx", "mlx"] | None = None
_active_backend_lock = threading.Lock()


def _resolve(backend: BackendType = "auto") -> Literal["onnx", "mlx"]:
    """Resolve and cache the active backend.

    Double-checked locking: concurrent first callers must not both run
    ``resolve_backend`` (it probes optional imports like mlx and the
    last writer would win, so two callers passing different ``backend``
    hints could observe different resolutions for the same process).
    The fast path stays lock-free once the backend is pinned.
    """
    global _active_backend
    if _active_backend is None:
        with _active_backend_lock:
            if _active_backend is None:
                _active_backend = resolve_backend(backend)
    return _active_backend


# ------------------------------------------------------------------ #
# Built-in backend registry                                            #
# ------------------------------------------------------------------ #
#
# The model-name -> embedding-impl dispatch used to live as a hardcoded
# if/elif chain in embed_texts / embed_query / warmup. Adding a new
# built-in family (e.g. another HF model variant) meant editing all
# three sites in lock-step and risked drift. The audit (2026-04-30)
# flagged this as an OCP violation.
#
# Now: a single ordered registry of (matcher, embed_batch, embed_query,
# warmup) tuples. The dispatch loop iterates the registry; the first
# matcher that returns True wins. The fallback entry has a matcher
# that always returns True and resolves onnx vs mlx internally; it
# must stay last in the list.
#
# This is internal: the public extension hook for users is still
# `register_encoder_resolver`. The built-in registry exists so the
# project's own backends compose by the same pattern (data, not
# branches) rather than three sites of hand-rolled dispatch.


def _gemma_batch(texts: list[str], model_name: str, _backend: BackendType) -> list[list[float]]:
    return _embed_gemma(texts, model_name)


def _gemma_query(text: str, model_name: str, _backend: BackendType) -> list[float]:
    return _query_gemma(text, model_name)


def _gemma_warmup(model_name: str, _backend: BackendType) -> None:
    _warmup_gemma(model_name)


def _hf_onnx_batch(texts: list[str], model_name: str, _backend: BackendType) -> list[list[float]]:
    return _embed_hf_onnx(texts, model_name)


def _hf_onnx_query(text: str, model_name: str, _backend: BackendType) -> list[float]:
    return _query_hf_onnx(text, model_name)


def _hf_onnx_warmup(model_name: str, _backend: BackendType) -> None:
    _warmup_hf_onnx(model_name)


def _default_batch(texts: list[str], model_name: str, backend: BackendType) -> list[list[float]]:
    """Fallback batch embedder: routes through onnx or mlx based on _resolve()."""
    resolved = _resolve(backend)
    if resolved == "mlx":
        return _embed_mlx(texts, model_name)
    return _embed_onnx(texts, model_name)


def _default_query(text: str, model_name: str, backend: BackendType) -> list[float]:
    """Fallback single-query embedder: same dispatch as :func:`_default_batch`."""
    resolved = _resolve(backend)
    if resolved == "mlx":
        return _query_mlx(text, model_name)
    return _query_onnx(text, model_name)


def _default_warmup(model_name: str, backend: BackendType) -> None:
    resolved = _resolve(backend)
    if resolved == "mlx":
        _warmup_mlx(model_name)
    else:
        _warmup_onnx(model_name)


def _matches_default(_model_name: str) -> bool:
    """Always-true matcher for the fallback entry. Stays last in the list."""
    return True


@dataclass(frozen=True)
class _BuiltinBackend:
    """A built-in embedding backend identified by a model-name matcher.

    The dispatch loop in :func:`embed_texts`, :func:`embed_query`, and
    :func:`warmup` iterates :data:`_BUILTIN_BACKENDS` in order; the
    first ``matches`` that returns ``True`` wins. Every entry exposes
    the same three callables so the dispatch loop never branches on
    which kind of backend it is calling.
    """

    name: str
    matches: Callable[[str], bool]
    embed_batch: Callable[[list[str], str, BackendType], list[list[float]]]
    embed_query: Callable[[str, str, BackendType], list[float]]
    warmup: Callable[[str, BackendType], None]


#: Built-in backends in dispatch order. The last entry is the
#: catch-all fallback (onnx vs mlx, resolved per-platform); it must
#: stay last because its matcher always returns ``True``.
_BUILTIN_BACKENDS: list[_BuiltinBackend] = [
    _BuiltinBackend(
        name="gemma",
        matches=_is_gemma_model,
        embed_batch=_gemma_batch,
        embed_query=_gemma_query,
        warmup=_gemma_warmup,
    ),
    _BuiltinBackend(
        name="jina_v5",
        matches=_is_jina_v5_model,
        embed_batch=_jina_v5_batch,
        embed_query=_jina_v5_query,
        warmup=_jina_v5_warmup,
    ),
    _BuiltinBackend(
        name="mdenseon",
        matches=_is_mdenseon_model,
        embed_batch=_mdenseon_batch,
        embed_query=_mdenseon_query,
        warmup=_mdenseon_warmup,
    ),
    _BuiltinBackend(
        name="bekko",
        matches=_is_bekko_model,
        embed_batch=_bekko_batch,
        embed_query=_bekko_query,
        warmup=_bekko_warmup,
    ),
    _BuiltinBackend(
        name="hf_onnx",
        matches=_is_hf_onnx_model,
        embed_batch=_hf_onnx_batch,
        embed_query=_hf_onnx_query,
        warmup=_hf_onnx_warmup,
    ),
    _BuiltinBackend(
        name="default",
        matches=_matches_default,
        embed_batch=_default_batch,
        embed_query=_default_query,
        warmup=_default_warmup,
    ),
]


def _resolve_builtin_backend(model_name: str) -> _BuiltinBackend:
    """Return the first built-in backend whose matcher accepts ``model_name``.

    The fallback entry (matcher returns ``True`` for any name) is
    always last in the list, so this function never raises -- it
    always returns at least the fallback. The explicit ``raise`` at
    the bottom is a defensive guard against a future edit that
    accidentally removes the fallback.
    """
    for be in _BUILTIN_BACKENDS:
        if be.matches(model_name):
            return be
    raise RuntimeError(
        f"No built-in backend matched {model_name!r}; the default "
        "fallback entry is missing from _BUILTIN_BACKENDS."
    )


def warmup(model_name: str, backend: BackendType = "auto") -> None:
    """Pre-load the embedding model to eliminate cold start latency.

    Args:
        model_name: Model identifier.
        backend: Backend to use — 'onnx', 'mlx', or 'auto'.
    """
    # Custom resolvers win over every built-in path (mirrors the
    # short-circuit in embed_texts / embed_query). A registered custom
    # encoder is responsible for its own initialization on first
    # `.encode()` call, so we simply skip built-in warmup rather than
    # warming the wrong backend with an unrecognised model name.
    if _resolve_custom_encoder(model_name) is not None:
        return
    _resolve_builtin_backend(model_name).warmup(model_name, backend)


# ------------------------------------------------------------------ #
# Daemon client -- use a running `vstash serve` for embedding           #
# ------------------------------------------------------------------ #

# Set VSTASH_EMBED_URL to force daemon usage (e.g. "http://127.0.0.1:8585").
# When unset, the client probes localhost:8585 once and caches the result.
#
# _VSTASH_IS_DAEMON is set by `vstash serve` to prevent the daemon
# process from delegating to itself (infinite recursion).
_daemon_url: str | None = os.getenv("VSTASH_EMBED_URL")
_daemon_checked: bool = False
_daemon_available: bool = False
_daemon_lock = threading.Lock()
_is_daemon: bool = os.getenv("_VSTASH_IS_DAEMON") == "1"

_DAEMON_DEFAULT_URL = "http://127.0.0.1:8585"
_DAEMON_TIMEOUT = 0.3  # seconds -- fast fail for localhost

# (url, model) pairs the running daemon cannot serve -- it only has its own warm
# model loaded. Cached on the first mismatch so a non-default model does not pay
# a full-batch HTTP round-trip on *every* embed call just to discard the result
# and re-embed locally. Cleared by _mark_daemon_unavailable (a daemon restart
# may load a different model).
_daemon_model_mismatch: set[tuple[str, str]] = set()


def _check_daemon() -> str | None:
    """Probe the daemon URL once. Returns URL if reachable, else None.

    Returns None immediately when running inside the daemon process
    to prevent infinite recursion. Probes both explicit VSTASH_EMBED_URL
    and the default localhost:8585, caching the result either way.
    """
    if _is_daemon:
        return None
    global _daemon_checked, _daemon_available, _daemon_url
    if _daemon_checked:
        return _daemon_url if _daemon_available else None
    with _daemon_lock:
        if _daemon_checked:
            return _daemon_url if _daemon_available else None
        url = (_daemon_url or _DAEMON_DEFAULT_URL).rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=_DAEMON_TIMEOUT):
                _daemon_url = url
                _daemon_available = True
                _logger.debug("vstash daemon detected at %s", _daemon_url)
        except Exception:
            _daemon_available = False
        _daemon_checked = True
        return _daemon_url if _daemon_available else None


def _mark_daemon_unavailable() -> None:
    """Mark daemon as unavailable after a failed request.

    Resets _daemon_checked so the next call re-probes. This handles
    daemon crashes gracefully: one failed request triggers a re-probe
    instead of paying the full HTTP timeout on every subsequent call.
    """
    global _daemon_checked, _daemon_available
    _daemon_available = False
    _daemon_checked = False
    # A restarted daemon may serve a different model, so re-evaluate mismatches.
    _daemon_model_mismatch.clear()


def _daemon_embed_query(text: str, url: str, model_name: str) -> list[float] | None:
    """Embed a single query via the daemon. Returns None on failure or model mismatch."""
    try:
        data = json.dumps({"text": text}).encode()
        req = urllib.request.Request(
            f"{url}/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            result = json.loads(resp.read())
            if result.get("model") != model_name:
                _logger.warning(
                    "Daemon model mismatch: requested %s, got %s. Falling back to "
                    "local and caching the mismatch so this model skips the daemon.",
                    model_name,
                    result.get("model"),
                )
                _daemon_model_mismatch.add((url, model_name))
                return None
            return result.get("embedding")
    except Exception:
        _mark_daemon_unavailable()
        return None


def _daemon_embed_texts(texts: list[str], url: str, model_name: str) -> list[list[float]] | None:
    """Embed a batch of texts via the daemon. Returns None on failure or model mismatch."""
    try:
        data = json.dumps({"texts": texts}).encode()
        req = urllib.request.Request(
            f"{url}/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            result = json.loads(resp.read())
            if result.get("model") != model_name:
                _logger.warning(
                    "Daemon model mismatch: requested %s, got %s. Falling back to "
                    "local and caching the mismatch so this model skips the daemon.",
                    model_name,
                    result.get("model"),
                )
                _daemon_model_mismatch.add((url, model_name))
                return None
            return result.get("embeddings")
    except Exception:
        _mark_daemon_unavailable()
        return None


def embed_texts(
    texts: list[str],
    model_name: str,
    backend: BackendType = "auto",
) -> list[list[float]]:
    """Embed a batch of texts.

    When a ``vstash serve`` daemon is running on localhost:8585
    (or at ``VSTASH_EMBED_URL``), the embedding is delegated to
    the daemon's warm model.  Falls back to local embedding on
    any failure.

    Args:
        texts: List of text strings to embed.
        model_name: Model identifier.
        backend: Backend to use — 'onnx', 'mlx', or 'auto'.

    Returns:
        List of float vectors, one per input text.
    """
    if not texts:
        return []

    # Custom resolvers win over every built-in path -- the daemon only
    # has the default model loaded, and name-based backend detection
    # (_is_gemma_model, _is_hf_onnx_model) would false-match a custom
    # name that happens to share a prefix.
    custom = _resolve_custom_encoder(model_name)
    if custom is not None:
        return _embed_via_custom(texts, custom)

    url = _check_daemon()
    if url is not None and (url, model_name) not in _daemon_model_mismatch:
        result = _daemon_embed_texts(texts, url, model_name)
        if result is not None and len(result) == len(texts):
            return result

    return _resolve_builtin_backend(model_name).embed_batch(texts, model_name, backend)


def embed_query(
    text: str,
    model_name: str,
    backend: BackendType = "auto",
) -> list[float]:
    """Embed a single query string. Optimized path for search.

    When a ``vstash serve`` daemon is running, delegates to the
    daemon's warm model.  Falls back to local embedding on failure.

    Args:
        text: Query string to embed.
        model_name: Model identifier.
        backend: Backend to use — 'onnx', 'mlx', or 'auto'.

    Returns:
        Float vector for the query.
    """
    # Custom resolvers win over every built-in path (see embed_texts).
    custom = _resolve_custom_encoder(model_name)
    if custom is not None:
        vecs = _embed_via_custom([text], custom)
        return vecs[0]

    url = _check_daemon()
    if url is not None and (url, model_name) not in _daemon_model_mismatch:
        result = _daemon_embed_query(text, url, model_name)
        if result is not None:
            return result

    return _resolve_builtin_backend(model_name).embed_query(text, model_name, backend)


def get_active_backend() -> str:
    """Return the name of the currently active embedding backend.

    Returns:
        'onnx', 'mlx', or 'not initialized'.
    """
    return _active_backend or "not initialized"

"""Optional late-interaction reranker (``[rerank]``): LightOn's mLateOn.

The hybrid search compares one vector per text. mLateOn (307M, Apache 2.0,
multilingual) keeps one 128-dim vector per *token* and scores a text by adding
up, for every token of the query, its best match in the text (MaxSim). That is
too much to compare with a whole store, so it only re-orders the first
``[rerank] candidates`` results.

Encoding a text costs far more than comparing it, so token vectors are kept in
the database (``rerank_vectors``, float16, 256 bytes per token). A search
encodes and stores the candidates that have none yet; ``vstash rerank-index``
does it for the whole store in advance.

Runs on onnxruntime + tokenizers, no PyTorch. Off by default. Measured in
``experiments/results/rerank_mlateon.md``.
"""

from __future__ import annotations

import logging
import os
import threading
import unicodedata
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .embed import _download_pinned, _length_batches
from .metrics import Timer

if TYPE_CHECKING:
    from .models import SearchResult
    from .store import VstashStore

logger = logging.getLogger(__name__)

MODEL = "lightonai/mLateOn"
REVISION = "bbd883ae1fadb563056ff73b1061ae8172a3fcda"
#: Stored next to the vectors: another model or revision makes them stale.
VECTORS_KEY = f"{MODEL}@{REVISION[:12]}"
DIM = 128

_QUERY_MARKER = 256000
_DOCUMENT_MARKER = 256001
# Four times the default chunk size; the end of a longer text is not read. The
# model takes 8192, but attention memory grows with the square of the length:
# one text of 8192 tokens needs 10 GB.
_MAX_TOKENS = 4096
_BATCH_ROWS = 16
_BATCH_TOKENS = 4096
_INDEX_CHUNKS = 64

RERANK_LATENCY_METRIC = "rerank_latency_ms"

_model: tuple | None = None
_model_lock = threading.Lock()


def _load() -> tuple:
    """Lazily download (pinned revision, 1.2 GB) and load the session + tokenizer."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                local_dir = _download_pinned(MODEL, REVISION, ("tokenizer.json", "model.onnx"))
                session = ort.InferenceSession(
                    os.path.join(local_dir, "model.onnx"), providers=["CPUExecutionProvider"]
                )
                tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
                tokenizer.enable_truncation(max_length=_MAX_TOKENS - 1)  # room for the marker
                tokenizer.no_padding()
                _model = (session, tokenizer)
    return _model


def _encode(texts: list[str], marker: int) -> list[np.ndarray]:
    """One ``(tokens, 128)`` array of unit vectors per text, in input order."""
    session, tokenizer = _load()
    # The marker that tells queries from documents goes right after <bos>.
    ids = [[e.ids[0], marker, *e.ids[1:]] for e in tokenizer.encode_batch(texts)]
    out: list[np.ndarray] = [np.empty((0, DIM), dtype=np.float32)] * len(texts)
    for batch in _length_batches([len(i) for i in ids], _BATCH_ROWS, _BATCH_TOKENS):
        input_ids = np.zeros((len(batch), len(ids[batch[0]])), dtype=np.int64)
        mask = np.zeros_like(input_ids)
        for row, i in enumerate(batch):
            input_ids[row, : len(ids[i])] = ids[i]
            mask[row, : len(ids[i])] = 1
        # One batch at a time per process: a single one can need 5 GB.
        with _model_lock:
            (vectors,) = session.run(None, {"input_ids": input_ids, "attention_mask": mask})
        for row, i in enumerate(batch):
            v = vectors[row, : len(ids[i])]
            out[i] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return out


def encode_query(text: str) -> np.ndarray:
    """Token vectors of a query."""
    return _encode([text], _QUERY_MARKER)[0]


def encode_passages(texts: list[str]) -> list[np.ndarray]:
    """Token vectors of stored texts, as float16 (same ranking, half the size)."""
    return [v.astype(np.float16) for v in _encode(texts, _DOCUMENT_MARKER)]


def similarity(query: np.ndarray, passage: np.ndarray) -> float:
    """Mean over the query's tokens of the cosine to their best match in ``passage``."""
    return float((query @ passage.astype(np.float32).T).max(axis=1).mean())


# Punctuation around a query that is not part of it. What can belong to an
# identifier stays: "C++", "C#", ".NET", "--flag".
_QUOTES = "\"'`«»“”‘’„「」『』"
_OPENING = " ¿¡([{（【" + _QUOTES
_CLOSING = " ?!.,;:…)]}）】？！。、，；：" + _QUOTES
# Scripts that put no space between words, or (Korean) between a word and its particles.
_UNSPACED = (
    "CJK",
    "IDEOGRAPHIC",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "THAI",
    "LAO",
    "KHMER",
    "MYANMAR",
)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _in_spaced_word(char: str) -> bool:
    """Whether ``char`` belongs to a word of a script that separates words with spaces."""
    if char == "_":
        return True
    # Letters, numbers, and the marks that are part of a word in Hindi or Arabic.
    return unicodedata.category(char)[0] in "LNM" and not unicodedata.name(char, "").startswith(
        _UNSPACED
    )


def _contains(text: str, query: str) -> bool:
    """Whether ``text`` has the whole ``query``, and not as a piece of a longer word.

    Both normalized. Where words are not separated by spaces, any occurrence counts.
    """
    start = text.find(query) if query else -1
    while start >= 0:
        before, after = text[:start][-1:], text[start + len(query) :][:1]
        joined_before = before and _in_spaced_word(before) and _in_spaced_word(query[0])
        joined_after = after and (
            after in "+#" or (_in_spaced_word(after) and _in_spaced_word(query[-1]))
        )
        if not joined_before and not joined_after:
            return True
        start = text.find(query, start + 1)
    return False


def rerank(store: VstashStore, query: str, results: list[SearchResult]) -> list[SearchResult]:
    """Re-order ``results`` by :func:`similarity` to ``query``.

    Texts that contain the whole query go first: someone who types just a code
    or a surname wants the text that has it, and among thousands of long texts
    the model prefers a similar-looking name in one out of eight.

    Every result carries it in ``rerank_score``. ``score`` keeps the values of
    the fused ranking, handed out again in the new order, so it still falls
    along the list and stays on the scale its other users expect.

    Raises when the model fails (no network for the first download, not enough
    memory); ``services.search.ranked_search`` then answers without it.
    """
    if len(results) < 2:
        return results
    with Timer(RERANK_LATENCY_METRIC):
        vectors = _candidate_vectors(store, results)
        q = encode_query(query)
        scores = [similarity(q, vectors[r.chunk_id]) for r in results]
    literal = _normalize(query).lstrip(_OPENING).rstrip(_CLOSING)
    has_query = [_contains(_normalize(r.text), literal) for r in results]
    # Stable: ties keep the hybrid order.
    order = sorted(range(len(results)), key=lambda i: (not has_query[i], -scores[i]))
    fused = sorted((r.score for r in results), reverse=True)
    return [
        results[i].model_copy(update={"score": s, "rerank_score": scores[i]})
        for i, s in zip(order, fused, strict=True)
    ]


def _candidate_vectors(store: VstashStore, results: list[SearchResult]) -> dict[int, np.ndarray]:
    """Stored token vectors of ``results``, encoding and storing the missing ones."""
    ids = [r.chunk_id for r in results]
    vectors = store.rerank_vectors(ids, VECTORS_KEY)
    missing = {r.chunk_id: r.text for r in results if r.chunk_id not in vectors}
    if missing:
        fresh = dict(zip(missing, encode_passages(list(missing.values())), strict=True))
        try:
            store.save_rerank_vectors(fresh, VECTORS_KEY)
        except Exception:
            # Busy or read-only database: the next search encodes them again.
            logger.warning("rerank: could not store token vectors", exc_info=True)
        vectors.update(fresh)
    return vectors


def index_store(store: VstashStore, progress: Callable[[int], None] | None = None) -> int:
    """Encode every chunk that has no token vectors yet; return how many.

    Saves as it goes, so an interrupted run continues where it stopped.
    """
    done = last = 0
    while chunks := store.chunks_without_rerank_vectors(VECTORS_KEY, _INDEX_CHUNKS, after=last):
        last = max(chunks)
        encoded = encode_passages(list(chunks.values()))
        store.save_rerank_vectors(dict(zip(chunks, encoded, strict=True)), VECTORS_KEY)
        done += len(chunks)
        if progress is not None:
            progress(len(chunks))
    return done

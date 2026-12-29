"""How much the keyword side of hybrid search weighs, per embedding model.

Adaptive RRF gives FTS5 up to 60% of the vote when a query's words are rare in
the store. That suits an English-only model such as BGE-small, but with a
multilingual model it hides notes written in another language: a Spanish
question about a French note has no word in common with it, so the keyword vote
goes to Spanish notes that merely share "de" or "el".

:data:`MODEL_KEYWORD_WEIGHTS` lowers that vote for the models where measurements
support it. The low weight applies only when the keywords carry no real
evidence (see :func:`has_keyword_evidence`); a lookup of a code, a name or a
few exact words keeps adaptive RRF. The ``[search]`` config section overrides
the registry.

This module has no vstash imports so config, store and adapters can all use it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

#: Keyword weight per model when the keywords carry no real evidence, measured
#: by ``experiments/multilingual_fusion.py`` (write-up in
#: ``experiments/results/multilingual_fusion.md``). Models not listed keep
#: adaptive RRF: BGE-small and multilingual MiniLM lose quality with a low
#: keyword weight, the rest have not been measured.
MODEL_KEYWORD_WEIGHTS: dict[str, float] = {
    "jinaai/jina-embeddings-v5-text-nano-retrieval": 0.1,
    "lightonai/mDenseOn": 0.1,
    "hotchpotch/bekko-embedding-v1-a25m": 0.1,
}

#: Share of the query (by IDF) the best keyword hit must contain.
EVIDENCE_COVERAGE = 0.6

#: How rare a matched code or name must be: a fraction of ``ln(chunks)``, the
#: IDF of a word that appears nowhere.
EVIDENCE_RARITY = 0.7


def keyword_weight(
    model: str | None, override: float | Literal["adaptive"] | None = None
) -> float | None:
    """Keyword weight for ``model``; ``None`` means plain adaptive RRF.

    ``override`` is ``[search] keyword_weight``: a number replaces the model's
    value, ``"adaptive"`` turns it off, ``None`` keeps the registry.
    """
    if override == "adaptive":
        return None
    if override is not None:
        return float(override)
    return MODEL_KEYWORD_WEIGHTS.get(model or "")


def has_keyword_evidence(
    words: Sequence[str],
    hit_terms: set[str],
    stem: Callable[[list[str]], list[str]],
    idf: dict[str, float],
    max_idf: float,
    is_stored: Callable[[str], bool],
) -> bool:
    """Whether the keywords say something about the query beyond common words.

    True when either

    - the hit contains at least :data:`EVIDENCE_COVERAGE` of the query,
      weighing each word by its IDF (words that are nowhere in the store count
      as the rarest), or
    - the query has a rare code or name that is in the store: a word with a
      digit, or with a capital letter outside the first position. Those are
      written the same in every language.

    Args:
        words: The query split on whitespace, original casing.
        hit_terms: Index terms of the best FTS5 hit.
        stem: Maps words to index terms (``VstashStore._stem_terms``).
        idf: IDF of every term in the index.
        max_idf: ``ln(chunks)``, used for words missing from the index.
        is_stored: Whether some chunk contains the word's terms in a row. Asked
            only for rare codes and names whose terms are all in the index.
    """
    asked = matched = 0.0
    for i, word in enumerate(words):
        terms = stem([word]) if len(word) > 1 else []
        if not terms:
            continue
        # "ZX-4821" is one word but two index terms: as rare as its rarest one.
        rarity = max(0.0, max(idf.get(t, max_idf) for t in terms))
        asked += rarity
        # Codes and names are looked up in the index, not in the best hit: in
        # "what did the note about ZX-4821 say?" a text full of the other
        # words often scores higher than the one with the code.
        code_or_name = any(c.isdigit() for c in word) or (i > 0 and any(c.isupper() for c in word))
        rare = rarity >= EVIDENCE_RARITY * max_idf > 0.0
        # Terms in the index are not enough: "ZX-9000" and "AB-4821" in two
        # notes do not make "ZX-4821" a stored code.
        if code_or_name and rare and all(t in idf for t in terms) and is_stored(word):
            return True
        if hit_terms.issuperset(terms):
            matched += rarity
    return asked > 0.0 and matched >= EVIDENCE_COVERAGE * asked

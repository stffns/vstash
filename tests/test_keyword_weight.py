"""Per-model keyword weight in hybrid search (``vstash/fusion.py``, ``[search]``)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from vstash.config import EmbeddingsConfig, SearchConfig, VstashConfig
from vstash.fusion import MODEL_KEYWORD_WEIGHTS, has_keyword_evidence, keyword_weight

from .conftest import requires_sqlite_vec

BGE = "BAAI/bge-small-en-v1.5"
MDENSEON = "lightonai/mDenseOn"
DIM = 384


def _cfg(model: str = BGE, **search) -> VstashConfig:
    return VstashConfig(embeddings=EmbeddingsConfig(model=model), search=SearchConfig(**search))


class TestResolution:
    def test_only_measured_models_have_a_weight(self) -> None:
        assert keyword_weight(MDENSEON) == MODEL_KEYWORD_WEIGHTS[MDENSEON] == 0.1
        assert keyword_weight("hotchpotch/bekko-embedding-v1-a25m") == 0.1
        for model in (BGE, "Stffens/bge-small-rrf-v3", "some/other-model", None):
            assert keyword_weight(model) is None

    def test_config_override(self) -> None:
        assert _cfg(MDENSEON).keyword_weight() == 0.1
        assert _cfg(MDENSEON, keyword_weight=0.3).keyword_weight() == 0.3
        assert _cfg(MDENSEON, keyword_weight="adaptive").keyword_weight() is None
        assert _cfg(BGE).keyword_weight() is None
        assert _cfg(BGE, keyword_weight=0.0).keyword_weight() == 0.0

    @pytest.mark.parametrize("bad", [-0.1, 1.5, "low"])
    def test_invalid_override_rejected_at_load(self, bad) -> None:
        with pytest.raises(ValueError):
            SearchConfig(keyword_weight=bad)

    @pytest.mark.parametrize(
        ("line", "expected"),
        [("", 0.1), ("keyword_weight = 0.2", 0.2), ('keyword_weight = "adaptive"', None)],
    )
    def test_toml_section(self, line: str, expected, tmp_path: Path, monkeypatch) -> None:
        from vstash.config import load_config

        f = tmp_path / "vstash.toml"
        f.write_text(f'[embeddings]\nmodel = "{MDENSEON}"\n[search]\n{line}\n')
        monkeypatch.setenv("VSTASH_CONFIG", str(f))
        assert load_config().keyword_weight() == expected


def _stem(words: list[str]) -> list[str]:
    """Stand-in for the FTS5 tokenizer: lowercase, split on punctuation."""
    text = "".join(c if c.isalnum() else " " for c in " ".join(words).lower())
    return sorted(set(text.split()))


class TestEvidence:
    N = 1000
    IDF = {
        "de": 0.1,
        "la": 0.1,
        "nota": 2.0,
        "budget": 6.0,
        "zx": 6.2,
        "4821": 6.2,
        "marta": 6.2,
        "2024": 1.0,
    }

    def _evidence(self, query: str, hit: str, stored: bool = True) -> bool:
        return has_keyword_evidence(
            query.split(), set(_stem([hit])), _stem, self.IDF, math.log(self.N), lambda _: stored
        )

    def test_common_words_are_not_evidence(self) -> None:
        assert not self._evidence("la reunión de presupuesto", "la casa de campo")

    def test_a_hit_covering_the_query_is(self) -> None:
        assert self._evidence("budget", "the budget is closed")
        assert self._evidence("nota de budget", "nota: budget de marzo")

    def test_partial_match_of_a_long_question_is_not(self) -> None:
        # "budget" is rare, but the question asks about four other rare things.
        assert not self._evidence("budget cuts proposed during spring", "the budget is closed")

    def test_code_inside_a_question(self) -> None:
        # The best hit need not be the text with the code.
        assert self._evidence("qué decía la nota sobre ZX-4821", "la nota de siempre")

    def test_code_that_is_not_stored(self) -> None:
        assert not self._evidence("qué decía la nota sobre QQ-1111", "la nota de siempre")
        # Both halves are in the index, but not together.
        query = "qué decía la nota sobre ZX-4821"
        assert not self._evidence(query, "la nota de siempre", stored=False)

    def test_common_number_is_not_a_code(self) -> None:
        assert not self._evidence("qué pasó durante el 2024 allí", "informe 2024")

    def test_name_needs_a_capital_past_the_first_word(self) -> None:
        assert self._evidence("qué asunto lleva Marta", "la nota de siempre")
        assert not self._evidence("qué asunto lleva marta", "la nota de siempre")
        assert not self._evidence("Marta qué asunto lleva entonces", "la nota de siempre")

    def test_empty_inputs(self) -> None:
        assert not self._evidence("", "algo")
        assert not has_keyword_evidence(["a", "¿"], set(), _stem, {}, 0.0, lambda _: True)


def _unit(*xs: float) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(xs)] = xs
    return (v / np.linalg.norm(v)).tolist()


QUERY = "cuándo se aprobó el presupuesto de la obra"


@requires_sqlite_vec
class TestSearch:
    """A Spanish question whose answer is stored in French, among Spanish notes."""

    def _open(self, tmp_path: Path, weight: float | None):
        from vstash.store import VstashStore

        store = VstashStore(
            str(tmp_path / f"k{weight}.db"), embedding_dim=DIM, keyword_weight=weight
        )
        store.add_document(
            path="fr",
            title="fr",
            chunks=["le budget du chantier fut validé mardi"],
            embeddings=[_unit(1.0, 0.95)],
        )
        for i in range(12):
            # The last Spanish notes share only function words with the query.
            store.add_document(
                path=f"es{i}",
                title=f"es{i}",
                chunks=[
                    f"el gato {i} se fue de la casa"
                    if i > 8
                    else f"cosa {i} suelta, código ZX-{i}00"
                ],
                embeddings=[_unit(1.0, 1.0 + i / 100)],
            )
        return store

    def _first(self, store, query: str = QUERY, **kw) -> str:
        return store.search(_unit(1.0), query, top_k=5, **kw)[0].path

    def test_answer_in_another_language_is_not_buried(self, tmp_path: Path) -> None:
        with self._open(tmp_path, None) as store:
            assert self._first(store) != "fr"  # the problem, with adaptive RRF
        with self._open(tmp_path, 0.1) as store:
            assert self._first(store) == "fr"

    def test_exact_code_still_wins(self, tmp_path: Path) -> None:
        with self._open(tmp_path, 0.1) as store:
            assert self._first(store, "ZX-700") == "es7"

    def test_code_split_across_notes_is_not_stored(self, tmp_path: Path) -> None:
        def fts_weight(store, code: str) -> float:
            query = f"qué decía la nota de la obra sobre {code}"
            hit = store.search(_unit(1.0), query, top_k=1, explain=True)[0]
            return hit.explain.rrf_fts_weight

        with self._open(tmp_path, None) as plain, self._open(tmp_path, 0.1) as low:
            for store in (plain, low):
                for path, text in (("a", "pieza QK-9000"), ("b", "pieza AB-4821")):
                    store.add_document(
                        path=path, title=path, chunks=[text], embeddings=[_unit(1.0, 1.5)]
                    )
            # Both halves are rare and stored, but never as one code.
            assert fts_weight(plain, "QK-4821") > 0.1
            assert fts_weight(low, "QK-4821") == pytest.approx(0.1)
            assert fts_weight(low, "4821-AB") == pytest.approx(0.1)
            for code in ("QK-9000", "AB-4821", "(ab-4821)?"):
                assert fts_weight(low, code) == fts_weight(plain, code) > 0.1

    def test_weights_shown_by_explain(self, tmp_path: Path) -> None:
        def weights(store, query: str, **kw):
            e = store.search(_unit(1.0), query, top_k=1, explain=True, **kw)[0].explain
            return e.rrf_vec_weight, e.rrf_fts_weight

        with self._open(tmp_path, None) as plain, self._open(tmp_path, 0.1) as low:
            assert weights(low, QUERY) == pytest.approx((0.9, 0.1))
            assert weights(low, "ZX-700") == weights(plain, "ZX-700")
            assert weights(plain, QUERY)[1] > 0.1
            # Anything the caller pins is left alone.
            pinned = {"vec_weight": 0.5, "fts_weight": 0.5}
            assert weights(low, QUERY, **pinned) == (0.5, 0.5)
            assert weights(low, QUERY, adaptive_rrf=False) == (0.6, 0.4)
            assert weights(low, QUERY, retrieval_mode="fts_only") == (0.0, 1.0)

    def test_never_raises_the_adaptive_weight(self, tmp_path: Path) -> None:
        long_query = "de la " * 30  # over 50 words: adaptive RRF gives keywords 0.1
        with self._open(tmp_path, 0.5) as store:
            r = store.search(_unit(1.0), long_query, top_k=1, explain=True)[0]
            assert r.explain.rrf_fts_weight == pytest.approx(0.1)

    def test_store_rejects_out_of_range(self, tmp_path: Path) -> None:
        from vstash.store import VstashStore

        with pytest.raises(ValueError, match="keyword_weight"):
            VstashStore(str(tmp_path / "x.db"), embedding_dim=DIM, keyword_weight=1.5)

    def test_store_opened_from_config(self, tmp_path: Path) -> None:
        from vstash._store_open import open_store_for_config

        for i, (cfg, expected) in enumerate(
            [(_cfg(BGE), None), (_cfg(MDENSEON), 0.1), (_cfg(BGE, keyword_weight=0.2), 0.2)]
        ):
            with open_store_for_config(cfg, db_path=str(tmp_path / f"{i}.db")) as store:
                assert store._keyword_weight == expected

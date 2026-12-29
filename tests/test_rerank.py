"""Optional reranker (``vstash/rerank.py``, ``[rerank]``), with a stand-in for the model."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from vstash import rerank
from vstash.config import LimitsConfig, RerankConfig, UsagePriorConfig, VstashConfig
from vstash.models import SearchResult
from vstash.services import search_with_embedding
from vstash.services.search import use_reranker
from vstash.store import VstashStore

from .conftest import requires_sqlite_vec

DIM = 384
QUERY = "budget approval"


def _unit(*xs: float) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    v[: len(xs)] = xs
    return (v / np.linalg.norm(v)).tolist()


# The hybrid search ranks them n0, n1, ... n5; only n4 is about the query.
TEXTS = [f"unrelated text number {i}" for i in range(4)] + ["the budget got approval", "last one"]


class FakeModel:
    """Each word is one token and one axis: MaxSim counts the query's words."""

    def __init__(self) -> None:
        self.encoded: list[str] = []
        self.words: dict[str, int] = {}
        self.error: Exception | None = None
        self.likes: str | None = None  # a text that matches any query

    def __call__(self, texts: list[str], marker: int) -> list[np.ndarray]:
        if self.error:
            raise self.error
        if marker == rerank._DOCUMENT_MARKER:
            self.encoded += texts
        rows = [[self.words.setdefault(w, len(self.words)) for w in t.split()] for t in texts]
        axes = np.eye(rerank.DIM, dtype=np.float32)
        return [axes if t == self.likes else axes[r] for t, r in zip(texts, rows, strict=True)]


@pytest.fixture
def model(monkeypatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(rerank, "_encode", fake)
    monkeypatch.setattr("vstash.services.search.embed_query", lambda *_: _unit(1.0))
    return fake


@pytest.fixture
def store(tmp_path: Path):
    with VstashStore(str(tmp_path / "r.db"), embedding_dim=DIM) as s:
        _fill(s)
        yield s


def _fill(store: VstashStore) -> None:
    for i, text in enumerate(TEXTS):
        store.add_document(
            path=f"n{i}", title=f"n{i}", chunks=[text], embeddings=[_unit(1.0, 0.5 + i / 100)]
        )


def _cfg(enabled: bool = True, **kw) -> VstashConfig:
    return VstashConfig(rerank=RerankConfig(enabled=enabled, **kw))


def _search(store: VstashStore, cfg: VstashConfig, **kw):
    kw = {"top_k": 2, "expand_window": 0, "vec_weight": 1.0, "fts_weight": 0.0} | kw
    return search_with_embedding(**({"cfg": cfg, "store": store, "query": QUERY} | kw))


def _paths(results) -> list[str]:
    return [r.path for r in results]


def test_batches_group_similar_lengths_within_the_caps() -> None:
    from vstash.embed import _length_batches

    assert _length_batches([10, 500, 12, 490], max_rows=16, max_tokens=1000) == [[1, 3], [2, 0]]
    assert _length_batches([5, 5, 5], max_rows=2, max_tokens=1000) == [[0, 1], [2]]
    # A text over the cap still goes, alone.
    assert _length_batches([9000, 10], max_rows=16, max_tokens=8192) == [[0], [1]]
    assert _length_batches([], max_rows=16, max_tokens=8192) == []


@pytest.mark.parametrize(
    ("query", "text", "found"),
    [
        ("zx-4821", "nota ZX-4821, urgente", True),
        ("zx-482", "nota ZX-4821", False),
        ("Ruiz", "Marta Ruizo", False),
        ("¿C++?", "guía de C++ moderno", True),
        ("C++", "guía de C para novatos", False),
        ("C", "guía de C++ y C#", False),
        ("C", "guía de C++ y de C", True),
        (".NET", "servicios en .NET 9", True),
        ("東京", "東京都の予算", True),
        ("ABC-12", "型番ABC-12は在庫あり", True),
        ("ABC-12", "型番ABC-123は在庫あり", False),
        ("서울", "서울에서 만나요", True),
        ("दिल", "दिल्ली में", False),
        ("दिल्ली", "नई दिल्ली में", True),
        ("jose\u0301", "José llamó", True),
        ("¿?", "¿? nada", False),
    ],
)
def test_contains_the_whole_query(query: str, text: str, found: bool) -> None:
    n = rerank._normalize
    literal = n(query).lstrip(rerank._OPENING).rstrip(rerank._CLOSING)
    assert rerank._contains(n(text), literal) is found


def test_one_batch_at_a_time(monkeypatch) -> None:
    running, most = 0, 0

    class Session:
        def run(self, _, inputs):
            nonlocal running, most
            running += 1
            most = max(most, running)
            time.sleep(0.01)
            running -= 1
            return (np.ones((*inputs["input_ids"].shape, rerank.DIM), dtype=np.float32),)

    class Tokenizer:
        def encode_batch(self, texts):
            return [type("E", (), {"ids": [2, 5, 6]}) for _ in texts]

    monkeypatch.setattr(rerank, "_model", (Session(), Tokenizer()))
    threads = [threading.Thread(target=rerank.encode_query, args=("x",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1


class TestWhenItRuns:
    def test_off_by_default(self) -> None:
        assert not use_reranker(VstashConfig(), None)

    def test_config_and_per_call_override(self) -> None:
        assert use_reranker(_cfg(), None)
        assert not use_reranker(_cfg(), False)
        assert use_reranker(_cfg(enabled=False), True)

    def test_config_yields_to_an_order_asked_for(self) -> None:
        assert not use_reranker(_cfg(), None, recency_boost=0.5)
        assert not use_reranker(_cfg(), None, retrieval_mode="fts_only")
        assert use_reranker(_cfg(), True, recency_boost=0.5)

    @pytest.mark.parametrize("bad", [0, 1, 501])
    def test_candidates_range(self, bad: int) -> None:
        with pytest.raises(ValueError):
            RerankConfig(candidates=bad)


@requires_sqlite_vec
class TestSearch:
    def test_off_leaves_the_search_alone(self, store, model) -> None:
        results = _search(store, _cfg(enabled=False))
        assert _paths(results) == ["n0", "n1"]
        assert results[0].rerank_score is None
        assert model.encoded == []

    def test_brings_up_a_result_from_below_top_k(self, store, model) -> None:
        plain = _search(store, _cfg(enabled=False), top_k=6)
        results = _search(store, _cfg())
        assert _paths(results) == ["n4", "n0"]  # ties keep the hybrid order
        assert [r.rerank_score for r in results] == [1.0, 0.0]
        # ``score`` stays sorted and on the scale of the hybrid ranking.
        assert [r.score for r in results] == [r.score for r in plain[:2]]

    @pytest.mark.parametrize("query", ["ZX-4821", "¿zx-4821?", "Marta  Ruiz"])
    def test_a_text_with_the_whole_query_goes_first(self, store, model, query) -> None:
        for path, text in (("near", "ZX-4822 Marta Ruizo"), ("exact", "nota ZX-4821, Marta Ruiz.")):
            store.add_document(path=path, title=path, chunks=[text], embeddings=[_unit(1.0, 0.5)])
        model.likes = "ZX-4822 Marta Ruizo"
        results = _search(store, _cfg(), query=query, top_k=3)
        assert _paths(results)[:2] == ["exact", "near"]
        assert results[0].rerank_score < results[1].rerank_score

    def test_only_the_candidates_take_part(self, store, model) -> None:
        assert _paths(_search(store, _cfg(candidates=3))) == ["n0", "n1"]
        assert len(model.encoded) == 3

    def test_top_k_above_candidates_is_honoured(self, store, model) -> None:
        assert len(_search(store, _cfg(candidates=2), top_k=6)) == 6

    def test_failure_keeps_the_hybrid_ranking(self, store, model, caplog) -> None:
        model.error = OSError("no network")
        with caplog.at_level(logging.WARNING):
            results = _search(store, _cfg())
        assert _paths(results) == ["n0", "n1"]
        assert "keeping the hybrid ranking" in caplog.text

    def test_failure_is_the_search_without_reranker(self, store, model, monkeypatch) -> None:
        model.error = OSError("no network")
        asked: list[int] = []
        search = store.search

        def spy(**kw):
            asked.append(kw["top_k"])
            return search(**kw)

        monkeypatch.setattr(store, "search", spy)
        failed = _search(store, _cfg())
        assert asked == [50, 2]
        assert failed == _search(store, _cfg(enabled=False))
        # The candidates did not widen the search: nothing to repeat.
        asked.clear()
        _search(store, _cfg(candidates=2))
        assert asked == [2]

    def test_a_larger_usage_pool_does_not_widen_it(self, store, model, monkeypatch) -> None:
        cfg = _cfg(candidates=2).model_copy(update={"usage_prior": UsagePriorConfig(enabled=True)})
        doc = store.chunk_doc_ids([6])[6]
        monkeypatch.setattr(store, "usage_prior_doc_weights", lambda *a, **k: {doc: 50.0})
        results = _search(store, cfg)
        assert len(model.encoded) == 2
        # The prior still reaches past the reranked ones.
        assert _paths(results) == ["n5", "n0"]
        assert results[0].rerank_score is None

    def test_nothing_relevant_does_not_run_it(self, store, model, monkeypatch) -> None:
        monkeypatch.setattr("vstash.services.search.embed_query", lambda *_: _unit(0.0, 0.0, 1.0))
        assert _search(store, _cfg(), min_relevance="medium") == []
        assert model.encoded == []

    def test_usage_prior_applies_on_top(self, store, model, monkeypatch) -> None:
        cfg = _cfg().model_copy(update={"usage_prior": UsagePriorConfig(enabled=True)})
        doc = store.chunk_doc_ids([1])[1]
        monkeypatch.setattr(store, "usage_prior_doc_weights", lambda *a, **k: {doc: 5.0})
        results = _search(store, cfg)
        assert _paths(results) == ["n0", "n4"]
        assert results[0].usage_boost > 1.0
        assert results[1].rerank_score == 1.0

    def test_sdk_passes_the_option_through(self, tmp_path: Path, model) -> None:
        from vstash import Memory

        toml = tmp_path / "vstash.toml"
        toml.write_text("")
        with Memory(toml, db=tmp_path / "sdk.db") as mem:
            _fill(mem._store)
            assert mem.search(QUERY, top_k=1, rerank=True)[0].path == "n4"
            assert mem.search(QUERY, top_k=1)[0].rerank_score is None


@requires_sqlite_vec
class TestStoredVectors:
    def test_each_text_is_encoded_once(self, store, model) -> None:
        _search(store, _cfg())
        assert sorted(model.encoded) == sorted(TEXTS)
        first = _paths(_search(store, _cfg()))
        assert first == ["n4", "n0"]
        assert len(model.encoded) == len(TEXTS)

    def test_round_trip_is_float16(self, store) -> None:
        v = np.random.default_rng(0).random((7, rerank.DIM), dtype=np.float32)
        store.save_rerank_vectors({1: v}, "m")
        out = store.rerank_vectors([1, 2], "m")
        assert list(out) == [1]
        np.testing.assert_array_equal(out[1], v.astype(np.float16))

    def test_another_model_makes_them_stale(self, store) -> None:
        v = np.ones((1, rerank.DIM), dtype=np.float32)
        store.save_rerank_vectors({1: v}, "old")
        assert store.rerank_vectors([1], "new") == {}
        assert 1 in store.chunks_without_rerank_vectors("new", 10)
        store.save_rerank_vectors({1: v}, "new")
        assert 1 not in store.chunks_without_rerank_vectors("new", 10)
        assert store.rerank_vectors([1], "old") == {}

    def test_deleted_with_the_document(self, store, model) -> None:
        rerank.index_store(store)
        store.delete_document("n4")
        count = store._conn.execute("SELECT COUNT(*) FROM rerank_vectors").fetchone()[0]
        assert count == len(TEXTS) - 1
        # A chunk deleted between the search and the save is skipped.
        store.save_rerank_vectors({5: np.ones((1, rerank.DIM))}, "m")
        assert store.rerank_vectors([5], "m") == {}

    def test_search_survives_a_failed_save(self, store, model, monkeypatch) -> None:
        def busy(*_):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(store, "save_rerank_vectors", busy)
        assert _paths(_search(store, _cfg())) == ["n4", "n0"]

    def test_index_store_continues_where_it_stopped(self, store, model, monkeypatch) -> None:
        monkeypatch.setattr(rerank, "_INDEX_CHUNKS", 2)
        _search(store, _cfg(candidates=3))
        steps: list[int] = []
        assert rerank.index_store(store, steps.append) == 3
        assert steps == [2, 1]
        assert rerank.index_store(store) == 0
        assert list(store.chunks_without_rerank_vectors("other", 10, after=4)) == [5, 6]
        assert store.clear_rerank_vectors() == len(TEXTS)


def test_single_result_does_not_load_the_model(model) -> None:
    only = [SearchResult(chunk_id=1, text="x", title="x", path="x", chunk=0, score=0.1)]
    assert rerank.rerank(None, QUERY, only) is only  # type: ignore[arg-type]
    assert model.encoded == []


@requires_sqlite_vec
class TestCli:
    @pytest.fixture
    def run(self, tmp_path: Path, monkeypatch, model):
        from vstash._store_open import open_store_for_config
        from vstash.cli import app
        from vstash.config import load_config

        toml = tmp_path / "vstash.toml"
        toml.write_text(f'[storage]\ndb_path = "{tmp_path / "cli.db"}"\n')
        monkeypatch.setenv("VSTASH_CONFIG", str(toml))
        monkeypatch.setattr("vstash.cli._app.warmup", lambda *_: None)
        monkeypatch.setattr("vstash.cli._search.embed_query", lambda *_: _unit(1.0))
        with open_store_for_config(load_config()) as store:
            _fill(store)

        def invoke(*args: str, config: str = ""):
            with toml.open("a") as f:
                f.write(config)
            return CliRunner().invoke(app, list(args))

        return invoke

    def _top(self, result) -> dict:
        return json.loads(result.output)["chunks"][0]

    def test_search_flag_and_config(self, run) -> None:
        query = "unrelated words"  # every keyword points away from n4
        assert "rerank_score" not in self._top(run("search", query, "--json", "-k", "1"))
        out = json.loads(run("search", QUERY, "--json", "-k", "1", "--rerank").output)
        assert [c["path"] for c in out["chunks"]] == ["n4"]
        on = run("search", query, "--json", "-k", "1", config="[rerank]\nenabled = true\n")
        assert "rerank_score" in self._top(on)
        assert "rerank_score" not in self._top(
            run("search", query, "--json", "-k", "1", "--no-rerank")
        )

    def test_not_with_all_profiles(self, run) -> None:
        assert run("search", QUERY, "--rerank", "-A").exit_code == 2

    def test_miss_analysis_needs_the_hybrid_ranking(self, run) -> None:
        on = "[rerank]\nenabled = true\n"
        for args in (("--miss-chunk", "5"), ("--miss", "text://x")):
            result = run("search", QUERY, *args, "--rerank", "--json")
            assert result.exit_code == 1
            assert "--no-rerank" in json.loads(result.output)["error"]
        assert "--no-rerank" in run("search", QUERY, "--miss-chunk", "5", config=on).output
        traced = run("search", QUERY, "--miss-chunk", "5", "--no-rerank", "--json")
        assert "stage_verdicts" in json.loads(traced.output)

    def test_index_command(self, run, model) -> None:
        result = run("rerank-index")
        assert result.exit_code == 0, result.output
        assert f"{len(TEXTS)} chunks" in result.output
        assert len(model.encoded) == len(TEXTS)
        assert f"{len(TEXTS)} chunks" in run("rerank-index", "--clear").output


@requires_sqlite_vec
def test_a_pool_above_the_sqlite_vec_limit_still_searches(tmp_path: Path) -> None:
    # The search asks for 3 x top_k neighbours; sqlite-vec accepts 4096.
    limits = LimitsConfig(max_top_k=1400)
    with VstashStore(str(tmp_path / "k.db"), embedding_dim=DIM, limits=limits) as store:
        _fill(store)
        assert len(store.search(_unit(1.0), QUERY, top_k=1400)) == len(TEXTS)

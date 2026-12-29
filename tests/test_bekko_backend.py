"""Built-in ``hotchpotch/bekko-embedding-v1-a25m`` backend, against a fake session."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vstash import embed as E

MODEL = "hotchpotch/bekko-embedding-v1-a25m"


class FakeTokenizer:
    """One token per word; id = word length."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_batch(self, texts: list[str]) -> list[SimpleNamespace]:
        self.seen += texts
        return [SimpleNamespace(ids=[len(w) for w in t.split()]) for t in texts]


class FakeSession:
    """Token vectors ``[id, 1]``, with garbage where the text is padded."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def run(self, outputs, feeds):
        assert outputs == ["last_hidden_state"]
        ids, mask = feeds["input_ids"], feeds["attention_mask"]
        self.shapes.append(ids.shape)
        tokens = np.stack([ids, np.ones_like(ids)], axis=-1).astype(np.float32)
        return [np.where(mask[..., None] == 1, tokens, 1e6)]


@pytest.fixture
def fake(monkeypatch):
    session, tokenizer = FakeSession(), FakeTokenizer()
    monkeypatch.setattr(E, "_bekko_cache", (session, tokenizer))
    monkeypatch.setattr(E, "_check_daemon", lambda *_: None)
    return session, tokenizer


def _expected(text: str) -> np.ndarray:
    mean = np.array([np.mean([len(w) for w in text.split()]), 1.0])
    return mean / np.linalg.norm(mean)


def test_unit_mean_of_the_tokens_without_padding_in_input_order(fake) -> None:
    session, _ = fake
    texts = ["a", "bbb cc d", "eeee ff", "g h i j kkkkk"]
    np.testing.assert_allclose(E.embed_texts(texts, MODEL), [_expected(t) for t in texts], 1e-6)
    assert session.shapes == [(4, 5)]


def test_queries_and_passages_go_in_as_they_are(fake) -> None:
    _, tokenizer = fake
    query = E.embed_query("hola mundo", MODEL)
    assert query == E.embed_texts(["hola mundo"], MODEL)[0]
    assert tokenizer.seen == ["hola mundo"] * 2


def test_batches_respect_the_caps(fake, monkeypatch) -> None:
    session, _ = fake
    monkeypatch.setattr(E, "_BEKKO_BATCH_SIZE", 3)
    monkeypatch.setattr(E, "_BEKKO_BATCH_TOKENS", 6)
    E.embed_texts(["a b c"] * 3 + ["x"] * 4, MODEL)
    assert session.shapes == [(2, 3), (2, 3), (3, 1)]


def test_empty(fake) -> None:
    session, _ = fake
    assert E.embed_texts([], MODEL) == []
    assert session.shapes == []


def test_loads_the_pinned_files(monkeypatch, tmp_path) -> None:
    asked = []

    def download(*args):
        asked.append(args)
        raise OSError("no network")

    monkeypatch.setattr(E, "_bekko_cache", None)
    monkeypatch.setattr(E, "_download_pinned", download)
    with pytest.raises(OSError, match="no network"):
        E.warmup(MODEL)
    assert asked == [(MODEL, E._BEKKO_REVISION, ("tokenizer.json", "onnx/model.onnx"))]
    assert E.get_embedding_dim(MODEL) == 384

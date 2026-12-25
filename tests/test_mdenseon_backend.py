"""Built-in ``lightonai/mDenseOn`` backend.

Checked against a fake session (no weights needed): queries and documents get
different prefixes, padded positions are masked, batches stay under the token
cap, output order follows the input, and missing weights say how to get them.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vstash import embed as E

MODEL = "lightonai/mDenseOn"


class _Enc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _FakeTokenizer:
    """One token per word; id = word length."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        self.seen += texts
        return [_Enc([len(w) for w in t.split()]) for t in texts]


class _FakeSession:
    """Embeds a row as [unmasked tokens, sum of unmasked ids]."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def run(self, outputs, feeds):
        assert outputs == ["sentence_embedding"]
        ids, mask = feeds["input_ids"], feeds["attention_mask"]
        assert ids.shape == mask.shape
        self.shapes.append(ids.shape)
        return [np.stack([mask.sum(1), (ids * mask).sum(1)], axis=1).astype(np.float32)]


@pytest.fixture
def fake():
    session, tokenizer = _FakeSession(), _FakeTokenizer()
    with (
        patch.object(E, "_init_mdenseon", return_value=(session, tokenizer)),
        patch.object(E, "_check_daemon", return_value=None),
    ):
        yield session, tokenizer


def test_known_dim() -> None:
    assert E.get_embedding_dim(MODEL) == 768


def test_query_and_document_prefixes(fake) -> None:
    _, tokenizer = fake
    E.embed_query("hola", MODEL)
    E.embed_texts(["uno", "dos"], MODEL)
    assert tokenizer.seen == ["query: hola", "document: uno", "document: dos"]


def test_mixed_lengths_are_padded_masked_and_returned_in_order(fake) -> None:
    session, _ = fake
    texts = ["a", "b c d", "", "ee ff", "g h i j k"]
    vecs = E.embed_texts(texts, MODEL)
    assert session.shapes == [(5, 6)]
    words = [("document: " + t).split() for t in texts]
    assert vecs == [[len(w), sum(map(len, w))] for w in words]


def test_batches_respect_size_and_token_caps(fake, monkeypatch) -> None:
    session, _ = fake
    monkeypatch.setattr(E, "_MDENSEON_BATCH_SIZE", 3)
    monkeypatch.setattr(E, "_MDENSEON_BATCH_TOKENS", 12)
    texts = ["x"] * 4 + ["a b c d e f g h i j k l m n"] + ["a b c d e"] * 3
    vecs = E.embed_texts(texts, MODEL)
    # 15 tokens alone (a single text may exceed the cap), 6-token pairs, then short ones.
    assert session.shapes == [(1, 15), (2, 6), (2, 6), (3, 2)]
    assert [v[0] for v in vecs] == [2, 2, 2, 2, 15, 6, 6, 6]


def test_empty(fake) -> None:
    session, _ = fake
    assert E.embed_texts([], MODEL) == []
    assert session.shapes == []


def test_missing_weights_say_how_to_export_them(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VSTASH_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(E, "_mdenseon_cache", None)
    with pytest.raises(FileNotFoundError, match=r"export_mdenseon_onnx\.py export") as err:
        E.warmup(MODEL)
    assert str(tmp_path) in str(err.value)


def test_export_script_matches_the_backend() -> None:
    """The script writes the revision and prefixes this backend expects."""
    script = Path(__file__).parents[1] / "experiments" / "export_mdenseon_onnx.py"
    src = script.read_text(encoding="utf-8")
    assert re.search(r'^REVISION = "(\w+)"', src, re.M).group(1) == E._MDENSEON_REVISION
    assert f'"{E._MDENSEON_QUERY_PREFIX}", "{E._MDENSEON_DOCUMENT_PREFIX}"' in src
    assert os.path.basename(E._MDENSEON_EXPORT_SCRIPT) == script.name


@pytest.mark.parametrize("passes", [True, False])
def test_export_publishes_only_checked_files(tmp_path: Path, monkeypatch, passes: bool) -> None:
    """A rejected export leaves the earlier weights in place and no leftovers."""
    script = Path(__file__).parents[1] / "experiments" / "export_mdenseon_onnx.py"
    spec = importlib.util.spec_from_file_location("export_mdenseon_onnx", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def write(root: Path, text: str) -> None:
        for name in mod.FILES:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)

    def check(_source: str, _out: Path, _tol: float) -> None:
        if not passes:
            raise SystemExit("ONNX and PyTorch vectors differ")

    monkeypatch.setattr(mod, "export", lambda _source, out: write(out, "new"))
    monkeypatch.setattr(mod, "check", check)
    write(tmp_path, "old")
    with contextlib.nullcontext() if passes else pytest.raises(SystemExit):
        mod.export_checked("src", tmp_path, 1e-5)
    assert {(tmp_path / n).read_text() for n in mod.FILES} == {"new" if passes else "old"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["onnx", "tokenizer.json"]

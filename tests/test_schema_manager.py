"""Focused tests for ``_SchemaManagerMixin`` (the #280 schema concern).

``test_schema_versioning.py`` covers the v1->v2 migration in depth; this module
exercises the rest of the mixin's surface — ``store_meta`` key/value access and
``check_embedding_drift`` — and pins the mixin into ``VstashStore``'s MRO.
"""

from __future__ import annotations

import pytest

from vstash.store import VstashStore
from vstash.store._schema import _SchemaManagerMixin


def test_schema_mixin_in_mro() -> None:
    assert _SchemaManagerMixin in VstashStore.__mro__


def test_meta_round_trip(sample_store: VstashStore) -> None:
    assert sample_store.get_meta("does-not-exist") is None
    sample_store.set_meta("custom_key", "value-1")
    assert sample_store.get_meta("custom_key") == "value-1"
    # set_meta upserts.
    sample_store.set_meta("custom_key", "value-2")
    assert sample_store.get_meta("custom_key") == "value-2"


def test_check_embedding_drift_claims_then_detects(sample_store: VstashStore) -> None:
    # Establish a known claimed model.
    sample_store.set_meta("embedding_model", "model-A")
    # Same model -> no drift.
    assert sample_store.check_embedding_drift("model-A") is None
    # Different model -> a mismatch warning that names both models.
    warning = sample_store.check_embedding_drift("model-B")
    assert warning is not None
    assert "model-A" in warning
    assert "model-B" in warning


def test_check_embedding_drift_first_open_is_silent(sample_store: VstashStore) -> None:
    # Clear any model meta so this exercises the first-open claim path.
    sample_store._conn.execute("DELETE FROM store_meta WHERE key = 'embedding_model'")
    sample_store._conn.commit()
    assert sample_store.check_embedding_drift("fresh-model") is None
    # The claim was persisted, so a re-check with the same model stays silent.
    assert sample_store.check_embedding_drift("fresh-model") is None


MULTILINGUAL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@pytest.mark.parametrize(
    ("stored", "current", "warns"),
    [
        ("0.9.1", "0.10.0", False),  # both mean pooling: identical vectors
        ("0.5.2", "0.9.1", False),
        ("0.4.2", "0.5.1", False),  # both CLS pooling
        ("0.5.1", "0.9.1", True),
        ("0.9.1", "0.5.1", True),  # a downgrade crosses it too
        ("unknown", "0.9.1", True),  # cannot tell: warn
        ("0.9.1", "unknown", True),
    ],
)
def test_fastembed_drift_only_warns_across_the_pooling_change(
    sample_store: VstashStore,
    monkeypatch: pytest.MonkeyPatch,
    stored: str,
    current: str,
    warns: bool,
) -> None:
    sample_store.set_meta("embedding_model", MULTILINGUAL)
    sample_store.set_meta("fastembed_version", stored)
    monkeypatch.setattr("vstash.store._schema._current_fastembed_version", lambda: current)
    warning = sample_store.check_embedding_drift(MULTILINGUAL)
    assert (warning is not None) is warns


def test_reindex_records_the_new_model(populated_store: VstashStore) -> None:
    """The drift warning says "run reindex"; doing so has to clear it."""
    dim = populated_store.embedding_dim
    populated_store.set_meta("embedding_model", "model-A")
    populated_store.set_meta("fastembed_version", "0.4.0")
    assert populated_store.check_embedding_drift(MULTILINGUAL) is not None

    populated_store.reindex(
        lambda texts: [[0.5] * dim for _ in texts], new_dim=dim, model_name=MULTILINGUAL
    )

    assert populated_store.get_meta("embedding_model") == MULTILINGUAL
    assert populated_store.get_meta("fastembed_version") != "0.4.0"
    assert populated_store.check_embedding_drift(MULTILINGUAL) is None


def test_failed_reindex_keeps_the_recorded_model(populated_store: VstashStore) -> None:
    populated_store.set_meta("embedding_model", "model-A")

    def boom(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("no model")

    with pytest.raises(RuntimeError, match="no model"):
        populated_store.reindex(boom, new_dim=populated_store.embedding_dim, model_name="model-B")
    assert populated_store.get_meta("embedding_model") == "model-A"

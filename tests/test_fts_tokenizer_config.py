"""``[storage] fts_tokenizer`` and ``vstash rebuild-fts``: accent-insensitive
keyword search reachable without writing Python."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from tests.conftest import requires_sqlite_vec
from vstash._store_open import open_store_for_config
from vstash.cli import app
from vstash.config import FtsTokenizer, StorageConfig, VstashConfig, load_config
from vstash.store import FTS_TOKENIZERS, VstashStore

pytestmark = requires_sqlite_vec

U61 = "porter unicode61 remove_diacritics 2"
DIM = 384  # default model (BGE-small); no model is loaded here
VEC = [1.0] + [0.0] * (DIM - 1)

runner = CliRunner()


def _keyword_hits(store: VstashStore, query: str, **kw) -> list[str]:
    hits = store.search(VEC, query, top_k=5, retrieval_mode="fts_only", **kw)
    return [h.path for h in hits]


def _add(store: VstashStore, path: str, text: str, **kw) -> None:
    store.add_document(path=path, title=path, chunks=[text], embeddings=[VEC], **kw)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated config + database; returns a writer for ``[storage]`` lines."""
    toml = tmp_path / "vstash.toml"
    db = tmp_path / "memory.db"

    def write(extra: str = "") -> Path:
        toml.write_text(f'[storage]\ndb_path = "{db.as_posix()}"\n{extra}\n', encoding="utf-8")
        return db

    monkeypatch.setenv("VSTASH_CONFIG", str(toml))
    monkeypatch.delenv("VSTASH_PROFILE", raising=False)
    monkeypatch.chdir(tmp_path)
    write()
    return write


class TestConfig:
    def test_config_accepts_exactly_what_the_store_accepts(self) -> None:
        assert set(get_args(FtsTokenizer)) == FTS_TOKENIZERS

    def test_unknown_tokenizer_fails_at_load(self) -> None:
        with pytest.raises(ValidationError, match="fts_tokenizer"):
            StorageConfig(fts_tokenizer="klingon")  # type: ignore[arg-type]

    def test_default_leaves_a_new_database_as_before(self, tmp_path: Path) -> None:
        cfg = VstashConfig(storage=StorageConfig(db_path=str(tmp_path / "m.db")))
        with open_store_for_config(cfg) as store:
            assert store.fts_tokenizer == "porter ascii"

    def test_toml_setting_reaches_a_new_database(self, project) -> None:
        project(f'fts_tokenizer = "{U61}"')
        with open_store_for_config(load_config()) as store:
            assert store.fts_tokenizer == U61
            _add(store, "/a", "La reunión con Álvaro sobre la migración")
            for query in ("reunion", "REUNIÓN", "alvaro", "migracion"):
                assert _keyword_hits(store, query) == ["/a"], query


class TestRebuildFtsCommand:
    def _seed(self) -> None:
        with open_store_for_config(load_config()) as store:
            _add(store, "/a", "La reunión con Álvaro")
            assert _keyword_hits(store, "reunion") == []

    def test_switches_an_existing_index(self, project) -> None:
        self._seed()
        result = runner.invoke(app, ["rebuild-fts", "--tokenizer", U61])
        assert result.exit_code == 0, result.output
        with open_store_for_config(load_config()) as store:
            assert store.fts_tokenizer == U61
            assert _keyword_hits(store, "reunion") == ["/a"]
            assert all(c.passed for c in store.integrity_check())

    def test_open_store_reports_a_rebuild_made_elsewhere(self, project) -> None:
        self._seed()
        with open_store_for_config(load_config()) as store:
            assert store.fts_tokenizer == "porter ascii"
            result = runner.invoke(app, ["rebuild-fts", "--tokenizer", U61])
            assert result.exit_code == 0, result.output
            assert store.fts_tokenizer == U61  # no search in between

    def test_defaults_to_the_toml_setting_without_warning(
        self, project, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._seed()
        project(f'fts_tokenizer = "{U61}"')
        with caplog.at_level("WARNING"):
            result = runner.invoke(app, ["rebuild-fts"])
        assert result.exit_code == 0, result.output
        assert "rebuild-fts" not in caplog.text
        with open_store_for_config(load_config()) as store:
            assert store.fts_tokenizer == U61

    def test_toml_alone_warns_with_the_command_to_run(
        self, project, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._seed()
        project(f'fts_tokenizer = "{U61}"')
        with caplog.at_level("WARNING"), open_store_for_config(load_config()) as store:
            assert store.fts_tokenizer == "porter ascii"
        assert "vstash rebuild-fts" in caplog.text

    def test_same_tokenizer_is_a_noop(self, project) -> None:
        self._seed()
        result = runner.invoke(app, ["rebuild-fts", "-t", "porter ascii"])
        assert result.exit_code == 0
        assert "Nothing to do" in result.output

    @pytest.mark.parametrize("args", [[], ["--tokenizer", "klingon"]])
    def test_missing_or_unknown_tokenizer_lists_the_options(self, project, args) -> None:
        db = project()
        result = runner.invoke(app, ["rebuild-fts", *args])
        assert result.exit_code == 2
        assert U61 in result.output
        assert not db.exists()  # rejected before touching the database

    def test_retired_claims_stay_hidden_after_a_rebuild(self, project) -> None:
        """The index is rebuilt from every chunk, retired ones included; the
        claim filter (#525) must still keep them out of keyword search."""
        with open_store_for_config(load_config()) as store:
            _add(store, "/vieja", "La reunión es el lunes", status="superado")
            _add(store, "/nueva", "La reunión es el martes", status="vigente")
        assert runner.invoke(app, ["rebuild-fts", "-t", U61]).exit_code == 0
        with open_store_for_config(load_config()) as store:
            assert _keyword_hits(store, "reunion") == ["/nueva"]
            both = _keyword_hits(store, "reunion", include_retired=True)
            assert sorted(both) == ["/nueva", "/vieja"]

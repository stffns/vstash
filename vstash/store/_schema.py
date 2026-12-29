"""Schema lifecycle for ``vstash.store``: DDL, migrations, and ``store_meta``.

Extracted from the store facade as the ``_SchemaManagerMixin`` step of the
#280 split. It is a mixin: ``VstashStore`` inherits it, and the methods rely
on instance state created in ``VstashStore.__init__`` (``self._conn``,
``self.embedding_dim``, ``self._write_lock``, ``self.db_path``), so the class
is never instantiated on its own.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..errors import SchemaVersionError
from ._common import FTS_TOKENIZERS, KNOWN_SCHEMA_VERSIONS, SCHEMA_VERSION

logger = logging.getLogger(__name__)

# fastembed release in which the multilingual models moved from CLS to mean
# pooling. Only vectors from different sides of it are incompatible.
_FASTEMBED_POOLING_CHANGE = (0, 5, 2)


def _current_fastembed_version() -> str:
    """Installed fastembed version, or ``"unknown"`` (best-effort)."""
    try:
        import fastembed

        return str(fastembed.__version__)
    except Exception:
        return "unknown"


def _uses_mean_pooling(fastembed_version: str) -> bool | None:
    """Whether that fastembed mean-pools the multilingual models.

    Returns ``None`` when the version cannot be parsed.
    """
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", fastembed_version)
    if match is None:
        return None
    return tuple(int(part or 0) for part in match.groups()) >= _FASTEMBED_POOLING_CHANGE


class _SchemaManagerMixin:
    """DDL creation, schema-version migration, and ``store_meta`` key/value access."""

    # Attributes supplied by the host class (``VstashStore.__init__``); declared
    # here so the mixin's required interface is explicit. The mixin is never
    # instantiated on its own, so these are only ever bound on the concrete store.
    _conn: sqlite3.Connection
    db_path: Path
    embedding_dim: int
    _write_lock: threading.Lock
    _fts_tokenizer: str
    _fts_tokenizer_requested: str | None
    _fts_schema_cookie: int | None
    _fts_sync_lock: threading.Lock

    def _create_tables(self, conn: sqlite3.Connection) -> None:
        """Initialize database schema if not present."""
        # Create tables first (without indexes on new columns)
        conn.executescript(f"""
            -- Document metadata.  content_hash is the SHA-256 hex of the
            -- raw ingested text (text:// ingest only for now); NULL for
            -- file/url docs and rows written by older builds.  Used for
            -- Tier-0 write-time dedup: a byte-identical re-remember is a
            -- NOOP instead of a re-embed.
            CREATE TABLE IF NOT EXISTS documents (
                id           TEXT PRIMARY KEY,
                path         TEXT NOT NULL,
                title        TEXT NOT NULL,
                source_type  TEXT NOT NULL DEFAULT 'file',
                collection   TEXT NOT NULL DEFAULT 'default',
                project      TEXT,
                layer        TEXT,
                tags         TEXT,
                content_hash TEXT,
                char_count   INTEGER DEFAULT 0,
                chunk_count  INTEGER DEFAULT 0,
                added_at     TEXT NOT NULL,
                -- Claim fields (memoria confiable, 2026-11-10). A claim is a
                -- fact or decision with a source and a state. charla is
                -- narrative: status 'relato'. A claim with no source_ref is
                -- stored as 'sin-fuente' instead of passing for knowledge.
                status       TEXT,
                source_ref   TEXT,
                valid_from   TEXT,
                valid_until  TEXT,
                supersedes   TEXT,
                confidence   REAL
            );

            -- Chunk text + position
            CREATE TABLE IF NOT EXISTS chunks (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                seq     INTEGER NOT NULL,
                text    TEXT NOT NULL
            );

            -- Vector index (sqlite-vec).  distance_metric=cosine is
            -- required (#272): sqlite-vec defaults to L2 which is only
            -- monotonic with cosine on unit-normalized embeddings and
            -- exceeds [0, 2] otherwise, breaking non-normalized models.
            -- v1 DBs get rebuilt on open via ``_migrate_v1_to_v2``.
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks
            USING vec0(embedding float[{self.embedding_dim}] distance_metric=cosine);

            -- Full-text search index (FTS5)
            -- content= makes it a content table — no duplicate text stored
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks
            USING fts5(text, content=chunks, content_rowid=id, tokenize='{self._fts_tokenizer}');

            -- FTS5 vocabulary table for IDF computation (adaptive RRF weights)
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks_vocab
            USING fts5vocab(fts_chunks, row);

            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);
            -- added_at is the dominant ORDER BY / range-filter column
            -- (list_documents, find_document, export_chunks, prune_documents,
            -- get_*_added_at). Without this index every such query does a
            -- filesort. Created here (idempotent) so existing DBs pick it up on
            -- next open.
            CREATE INDEX IF NOT EXISTS idx_documents_added_at ON documents(added_at);

            -- Search statistics for adaptive relevance threshold
            CREATE TABLE IF NOT EXISTS search_stats (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                spread     REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            -- Search event telemetry for validating relevance signal.
            -- ``miss_hint`` (issue #157 part 3, 2026-04-21) is a small
            -- JSON blob populated by ``record_search_event`` when a
            -- query returned empty / all-low results; consumed by
            -- ``vstash why --recent`` for post-hoc diagnosis.
            CREATE TABLE IF NOT EXISTS search_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                query           TEXT NOT NULL,
                best_distance   REAL NOT NULL,
                relevance_tier  TEXT NOT NULL,
                result_count    INTEGER NOT NULL,
                dismissed       INTEGER NOT NULL DEFAULT 0,
                created_at      TEXT NOT NULL,
                miss_hint       TEXT,
                query_embedding BLOB
            );

            -- Store metadata: key-value table for tracking what the
            -- current DB was built with.  Used to detect embedding model
            -- drift (e.g. query embedded with one model, corpus embedded
            -- with another) which would silently degrade retrieval.
            CREATE TABLE IF NOT EXISTS store_meta (
                key        TEXT PRIMARY KEY,
                value      TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_search_events_tier
            ON search_events(relevance_tier, created_at);

            -- Usage log: the ranked chunks each search actually returned
            -- to its caller, one row per (event, rank).  ``used`` flips
            -- to 1 when the caller reports the result was consumed
            -- (``mark_result_used``), which turns "returned and used" vs
            -- "returned and ignored" into an implicit relevance label for
            -- retrain.  Both FKs cascade: pruning search_events (rolling
            -- cap, ``vstash compact``) or deleting a document (its chunks)
            -- drops the matching rows, so labels never point at chunk
            -- ids that no longer exist.  Additive table created with
            -- IF NOT EXISTS, so no SCHEMA_VERSION bump: older builds
            -- open the DB unchanged and newer builds add it on open.
            CREATE TABLE IF NOT EXISTS search_results (
                event_id  INTEGER NOT NULL
                          REFERENCES search_events(id) ON DELETE CASCADE,
                rank      INTEGER NOT NULL,
                chunk_id  INTEGER NOT NULL
                          REFERENCES chunks(id) ON DELETE CASCADE,
                score     REAL NOT NULL,
                used      INTEGER NOT NULL DEFAULT 0,
                used_at   TEXT,
                PRIMARY KEY (event_id, rank)
            ) WITHOUT ROWID;

            -- Child-side index for the chunks(id) cascade: without it every
            -- chunk delete would scan search_results.
            CREATE INDEX IF NOT EXISTS idx_search_results_chunk
            ON search_results(chunk_id);

            -- Partial index over the (few) used rows: the opt-in usage
            -- prior looks up "events where something was used" on every
            -- search, and without it that is a scan of every result row.
            CREATE INDEX IF NOT EXISTS idx_search_results_used
            ON search_results(event_id) WHERE used = 1;

            -- Token vectors of the optional reranker (vstash/rerank.py):
            -- float16, 128 per token.  ``model`` names the model revision
            -- that made them.  Additive like search_results.
            CREATE TABLE IF NOT EXISTS rerank_vectors (
                chunk_id  INTEGER PRIMARY KEY
                          REFERENCES chunks(id) ON DELETE CASCADE,
                model     TEXT NOT NULL,
                vectors   BLOB NOT NULL
            );

            -- Auto-sync FTS5 when chunks are deleted directly
            CREATE TRIGGER IF NOT EXISTS trg_chunks_delete
            AFTER DELETE ON chunks
            BEGIN
                INSERT INTO fts_chunks(fts_chunks, rowid, text)
                VALUES('delete', OLD.id, OLD.text);
            END;
        """)
        conn.commit()

        # Migrate first — columns must exist before creating indexes on them
        self._migrate_schema(conn)

        # Create indexes on potentially-new columns (safe after migration)
        conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_documents_collection
            ON documents(collection);
            CREATE INDEX IF NOT EXISTS idx_documents_project
            ON documents(project);
            CREATE INDEX IF NOT EXISTS idx_documents_layer
            ON documents(layer);
        """)
        conn.commit()

        # Schema version check (#135).  Stamps fresh DBs with the
        # current SCHEMA_VERSION and validates existing DBs against
        # the known set.  Legacy DBs created before this stamp existed
        # are treated as v1 — that's the only schema vstash has shipped.
        self._check_schema_version(conn)
        self._adopt_fts_tokenizer(conn)

    def _adopt_fts_tokenizer(self, conn: sqlite3.Connection, *, warn: bool = True) -> bool:
        """Make ``self._fts_tokenizer`` the tokenizer ``fts_chunks`` really uses.

        ``CREATE VIRTUAL TABLE IF NOT EXISTS`` is a no-op on an existing
        database, so the constructor argument only takes effect when the
        index is first created. The index's own DDL is the source of truth:
        adaptive RRF stems query terms with ``_stem_terms`` and looks them up
        in the index vocabulary, and a mismatch would silently turn every
        lookup into a miss. Asking for a different tokenizer on an existing
        database is therefore not an error -- the store keeps working with
        the index it has and says how to switch.

        Also records ``PRAGMA schema_version`` so :meth:`_sync_fts_tokenizer`
        can tell when another connection changed the schema.

        Returns:
            ``True`` when ``self._fts_tokenizer`` changed.
        """
        self._fts_schema_cookie = conn.execute("PRAGMA schema_version").fetchone()[0]
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'fts_chunks'"
        ).fetchone()
        found = re.search(r"tokenize\s*=\s*'([^']*)'", row[0] or "") if row else None
        if found is None:
            return False
        actual = found.group(1)
        requested = self._fts_tokenizer_requested
        if warn and requested is not None and requested != actual:
            logger.warning(
                "fts_tokenizer=%r requested but %s was indexed with %r; keeping the "
                "existing index. Run `vstash rebuild-fts` or call "
                "VstashStore.rebuild_fts(%r) to switch.",
                requested,
                self.db_path,
                actual,
                requested,
            )
        changed = actual != self._fts_tokenizer
        self._fts_tokenizer = actual
        return changed

    def _sync_fts_tokenizer(self) -> None:
        """Re-read the index tokenizer if the schema changed under this store.

        ``rebuild_fts`` run from another store or process replaces
        ``fts_chunks``; this instance would otherwise keep stemming query
        terms, building IDF and serving cached results for the old
        tokenizer. ``PRAGMA schema_version`` is a header read, so the check
        costs next to nothing when nothing changed.

        Runs on every search, cache hits included, so it is serialized:
        concurrent searches on a shared store would otherwise execute the
        same cached statement on ``self._conn`` at once.
        """
        with self._fts_sync_lock:
            cookie = self._conn.execute("PRAGMA schema_version").fetchone()[0]
            if cookie == self._fts_schema_cookie:
                return
            if self._adopt_fts_tokenizer(self._conn, warn=False):
                self._idf_cache = None
                self._bump_cache_epoch()

    def rebuild_fts(self, tokenizer: str) -> None:
        """Rebuild the keyword index with another FTS5 tokenizer.

        Drops ``fts_chunks`` and re-tokenizes every chunk from the
        ``chunks`` table (the index is an external-content table, so no text
        is lost). Atomic: a failure leaves the previous index in place. Vectors
        are untouched -- no re-embedding. Cost is one pass over the chunk text.
        """
        if tokenizer not in FTS_TOKENIZERS:
            raise ValueError(
                f"tokenizer must be one of {sorted(FTS_TOKENIZERS)}; got {tokenizer!r}"
            )
        if self._batch_depth > 0:
            raise RuntimeError("rebuild_fts() cannot run inside batch_mode()")
        with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DROP TABLE IF EXISTS fts_chunks_vocab")
                self._conn.execute("DROP TABLE IF EXISTS fts_chunks")
                self._conn.execute(
                    "CREATE VIRTUAL TABLE fts_chunks USING fts5("
                    f"text, content=chunks, content_rowid=id, tokenize='{tokenizer}')"
                )
                self._conn.execute(
                    "CREATE VIRTUAL TABLE fts_chunks_vocab USING fts5vocab(fts_chunks, row)"
                )
                self._conn.execute("INSERT INTO fts_chunks(fts_chunks) VALUES('rebuild')")
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        self._fts_tokenizer = tokenizer
        self._fts_tokenizer_requested = tokenizer
        self._fts_schema_cookie = self._conn.execute("PRAGMA schema_version").fetchone()[0]
        # Everything derived from the old tokenization is stale. The
        # per-thread stemming connections are not closed here: a search on
        # another thread may be using its own right now. ``_stem_terms``
        # notices the tokenizer change and replaces each one on its owner
        # thread.
        self._idf_cache = None
        self._bump_cache_epoch()

    def _check_schema_version(self, conn: sqlite3.Connection) -> None:
        """Read or stamp the schema version in ``store_meta``.

        The vec_chunks DDL is the authoritative signal: if it already
        contains ``distance_metric=cosine`` the DB is effectively v2,
        regardless of whether the schema_version row was stamped.  This
        lets us safely re-open DBs created by any prior vstash build,
        including pre-v0.25 unstamped ones and empty pre-v0.25 DBs that
        have no embeddings yet.

        Flow:

        1. Always call :meth:`_migrate_v1_to_v2`; that method is a no-op
           if the ``vec_chunks`` DDL already declares cosine metric.
        2. Read the existing schema_version row.
        3. If we migrated, or the row is missing or stamped v1, promote
           it to the current SCHEMA_VERSION.
        4. Reject any stamped version we do not recognize with
           :class:`SchemaVersionError`.
        """
        from .. import __version__ as _vstash_version

        migrated = self._migrate_v1_to_v2(conn)

        pre_row = conn.execute(
            "SELECT value FROM store_meta WHERE key = 'schema_version'"
        ).fetchone()
        stored_version = str(pre_row["value"]) if pre_row else None

        if stored_version is None or stored_version == "1" or migrated:
            existing = SCHEMA_VERSION
        else:
            existing = stored_version

        # Reject unknown versions BEFORE stamping anything: refusing to
        # open a future DB must leave its store_meta untouched (the
        # newer build's vstash_version row in particular), so the
        # refused open is a pure no-op on the file.
        if existing not in KNOWN_SCHEMA_VERSIONS:
            msg = (
                f"Database at {self.db_path} declares schema_version={existing!r}, "
                f"which this build of vstash ({_vstash_version}) does not recognize. "
                f"Known versions: {sorted(KNOWN_SCHEMA_VERSIONS)}. "
                f"Upgrade vstash or restore the DB from a compatible backup."
            )
            raise SchemaVersionError(msg)

        now_iso = datetime.now(timezone.utc).isoformat()
        # Autocommit mode: stamp both meta rows in one explicit transaction so
        # a failure between them can't leave schema_version written without the
        # matching vstash_version (in deferred mode the implicit transaction
        # batched the pair).
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT OR REPLACE INTO store_meta (key, value, updated_at) VALUES (?, ?, ?)",
                ["schema_version", existing, now_iso],
            )
            conn.execute(
                "INSERT OR REPLACE INTO store_meta (key, value, updated_at) VALUES (?, ?, ?)",
                ["vstash_version", _vstash_version, now_iso],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _migrate_v1_to_v2(self, conn: sqlite3.Connection) -> bool:
        """In-place migrate a v1 DB's ``vec_chunks`` to cosine metric.

        v1 created ``vec_chunks`` as ``vec0(embedding float[N])`` which
        sqlite-vec treats as L2.  v2 requires ``distance_metric=cosine``.
        The stored float bytes are identical under both metrics, so the
        migration reads every ``(rowid, embedding)`` row, drops the old
        virtual table, creates a new one with cosine, and bulk-reinserts
        the same bytes.  No re-embedding required.

        Atomic: the whole rebuild runs inside a ``BEGIN IMMEDIATE``
        transaction so a crash between ``DROP`` and the bulk ``INSERT``
        rolls back both DDL and data, and a second process attempting
        the same migration concurrently hits ``SQLITE_BUSY`` rather than
        racing on the table drop.

        Idempotent: on re-entry the ``sqlite_master`` DDL is inspected
        first; if it already declares cosine metric we return ``False``
        without touching the table.

        Returns:
            ``True`` if the migration rebuilt the table, ``False`` if it
            was already cosine (no-op).
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        if row is None:
            # Defensive: ``_create_schema`` creates ``vec_chunks`` before
            # this runs, but the check keeps the function safe as a
            # standalone helper.
            return False
        if self._ddl_declares_cosine(row["sql"]):
            return False

        # BEGIN IMMEDIATE acquires the reserved lock up front, so a
        # concurrent process opening the same v1 DB blocks here instead
        # of racing on the DROP.  The transaction covers DDL + bulk
        # insert so a crash rolls back to the L2 state rather than
        # leaving an empty cosine table with no embeddings.
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-check under the lock in case a concurrent process
            # completed the migration between our pre-check and BEGIN.
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
            ).fetchone()
            if row is None or self._ddl_declares_cosine(row["sql"]):
                conn.rollback()
                return False

            # Copy entirely in SQL so we never materialize the full
            # embedding blob in Python memory -- at 384-dim float32 a
            # million rows is ~1.5 GB which a naive ``fetchall`` +
            # ``executemany`` would paginate through Python lists.
            #
            # Two non-obvious choices:
            #
            # 1. The backup is a regular (not ``vec0``) table so the
            #    vec0 shadow tables don't collide with the real
            #    ``vec_chunks`` ones during the rebuild.  ``ALTER TABLE
            #    RENAME`` on vec0 is a trap because the shadow tables
            #    (``vec_chunks_chunks``, ``vec_chunks_rowids``, ...)
            #    keep the original name and every subsequent query
            #    fails with ``no such table: main.vec_chunks_chunks``.
            #
            # 2. The backup lives in ``TEMP`` so it does not grow the
            #    main DB file.  SQLite does not auto-shrink the main
            #    DB after ``DROP TABLE``; pages stay on the freelist
            #    and a migration on a large store would permanently
            #    ~double the file size until a manual ``VACUUM``.
            #    TEMP tables write to the per-connection temp DB and
            #    disappear on connection close.
            conn.execute(
                "CREATE TEMP TABLE _vec_chunks_v2_backup "
                "(rowid INTEGER PRIMARY KEY, embedding BLOB)"
            )
            # ``cursor.rowcount`` on an ``INSERT INTO ... SELECT``
            # returns the number of rows inserted without the extra
            # table scan that a follow-up ``SELECT COUNT(*)`` would
            # cost on large stores.
            cursor = conn.execute(
                "INSERT INTO _vec_chunks_v2_backup (rowid, embedding) "
                "SELECT rowid, embedding FROM vec_chunks"
            )
            row_count = cursor.rowcount
            conn.execute("DROP TABLE vec_chunks")
            conn.execute(
                f"CREATE VIRTUAL TABLE vec_chunks "
                f"USING vec0(embedding float[{self.embedding_dim}] distance_metric=cosine)"
            )
            conn.execute(
                "INSERT INTO vec_chunks (rowid, embedding) "
                "SELECT rowid, embedding FROM _vec_chunks_v2_backup"
            )
            conn.execute("DROP TABLE _vec_chunks_v2_backup")
            # Clear adaptive-threshold history: spread values recorded
            # under L2 are not comparable to cosine spreads.  Dropping
            # them lets the rolling window repopulate from v2 searches.
            conn.execute("DELETE FROM search_stats")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        logger.info(
            "Migrated vec_chunks from L2 to cosine metric (schema v1 -> v2, %d embeddings rebuilt)",
            row_count,
        )
        return True

    @staticmethod
    def _ddl_declares_cosine(ddl: str | None) -> bool:
        """Whitespace-insensitive check for ``distance_metric=cosine``.

        sqlite_master stores DDL verbatim, including whitespace, so a
        naive substring check would miss ``distance_metric = cosine`` or
        similar variants.  Strip whitespace and lower-case before the
        compare.
        """
        if not ddl:
            return False
        normalized = "".join(ddl.lower().split())
        return "distance_metric=cosine" in normalized

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Add missing columns to existing databases."""
        doc_columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
        migrations: list[str] = []
        if "collection" not in doc_columns:
            migrations.append(
                "ALTER TABLE documents ADD COLUMN collection TEXT NOT NULL DEFAULT 'default'"
            )
        if "project" not in doc_columns:
            migrations.append("ALTER TABLE documents ADD COLUMN project TEXT")
        if "layer" not in doc_columns:
            migrations.append("ALTER TABLE documents ADD COLUMN layer TEXT")
        if "tags" not in doc_columns:
            migrations.append("ALTER TABLE documents ADD COLUMN tags TEXT")
        if "content_hash" not in doc_columns:
            migrations.append("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        # Claim fields. Additive, so no SCHEMA_VERSION bump is needed, as
        # with the columns above.
        for _claim_column in (
            "status",
            "source_ref",
            "valid_from",
            "valid_until",
            "supersedes",
        ):
            if _claim_column not in doc_columns:
                migrations.append(f"ALTER TABLE documents ADD COLUMN {_claim_column} TEXT")
        if "confidence" not in doc_columns:
            migrations.append("ALTER TABLE documents ADD COLUMN confidence REAL")

        # miss_hint column on search_events (issue #157 part 3, 2026-04-21)
        event_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(search_events)").fetchall()
        }
        if event_columns and "miss_hint" not in event_columns:
            migrations.append("ALTER TABLE search_events ADD COLUMN miss_hint TEXT")
        # query_embedding on search_events: float32 bytes of the query vector,
        # read by the opt-in query-conditioned usage prior.
        if event_columns and "query_embedding" not in event_columns:
            migrations.append("ALTER TABLE search_events ADD COLUMN query_embedding BLOB")

        # Frequency + decay scoring columns on chunks
        chunk_columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()}
        if "access_count" not in chunk_columns:
            migrations.append("ALTER TABLE chunks ADD COLUMN access_count INTEGER DEFAULT 0")
        if "last_accessed_at" not in chunk_columns:
            migrations.append("ALTER TABLE chunks ADD COLUMN last_accessed_at TEXT")
        if "created_at" not in chunk_columns:
            migrations.append("ALTER TABLE chunks ADD COLUMN created_at TEXT")

        # Autocommit mode: run the ALTER TABLE batch AND the created_at
        # backfill in ONE explicit transaction. The backfill only runs in
        # the call that ADDS the column (guard below uses the pre-ALTER
        # column snapshot), so committing the ALTER separately would mean
        # a crash between the two leaves legacy rows NULL forever -- the
        # reopen sees the column exists and never backfills.
        if migrations:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for sql in migrations:
                    conn.execute(sql)
                # Backfill created_at from parent document's added_at
                if "created_at" not in chunk_columns:
                    conn.execute("""
                        UPDATE chunks SET created_at = (
                            SELECT d.added_at FROM documents d WHERE d.id = chunks.doc_id
                        ) WHERE created_at IS NULL
                    """)
                # Claim backfill, only in the call that ADDS the column.
                # Rows written before this schema never had a source, so a
                # legacy hecho/decision is 'sin-fuente', not 'vigente'; a
                # charla is narrative.
                if "status" not in doc_columns:
                    conn.execute("""
                        UPDATE documents SET status = CASE
                            WHEN layer IN ('hecho', 'decision') THEN 'sin-fuente'
                            ELSE 'relato'
                        END
                        WHERE status IS NULL
                    """)
                conn.commit()
            except Exception:
                conn.rollback()
                raise

        # Fix v0.5.0 data: ingestion set access_count=1 for chunks that were
        # never actually searched. Detect by access_count=1 + no
        # last_accessed_at. Independent of the ALTER batch (the column
        # already existed); a single UPDATE is atomic on its own under
        # autocommit.
        if "access_count" in chunk_columns:
            conn.execute("""
                UPDATE chunks SET access_count = 0
                WHERE access_count = 1 AND last_accessed_at IS NULL
            """)

        # Search hides superseded/refuted claims on every query, so the
        # status column is worth an index (idempotent on existing DBs).
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)")

    # ------------------------------------------------------------------ #
    # Store metadata (key/value)                                            #
    # ------------------------------------------------------------------ #

    def get_meta(self, key: str) -> str | None:
        """Read a key from the store_meta table.  Returns None if unset."""
        row = self._conn.execute("SELECT value FROM store_meta WHERE key = ?", [key]).fetchone()
        return str(row["value"]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        """Upsert a key into the store_meta table."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._write_lock:
            self._conn.execute(
                "INSERT INTO store_meta (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                [key, value, now_iso],
            )
            self._conn.commit()

    def check_embedding_drift(self, current_model: str) -> str | None:
        """Detect if the current embedding model differs from what the
        DB was built with.  Returns a warning message if drift is
        detected, or None if everything matches.

        This is the single most important check a substrate can do for
        a user: embedding model drift silently degrades retrieval
        quality without producing any visible error.

        On first use (empty store_meta), this sets the model name and
        returns None.  Subsequent opens compare and warn on mismatch.
        """
        stored_model = self.get_meta("embedding_model")
        stored_fastembed = self.get_meta("fastembed_version")
        current_fastembed = _current_fastembed_version()

        if stored_model is None:
            # First time seeing metadata — claim the DB with the current
            # model so future opens can detect drift.
            self.set_meta("embedding_model", current_model)
            self.set_meta("fastembed_version", current_fastembed)
            return None

        if stored_model != current_model:
            return (
                f"Embedding model mismatch: this database was built with "
                f"'{stored_model}' but the current config uses '{current_model}'. "
                f"Query embeddings and stored embeddings are incompatible. "
                f"Run `vstash reindex --model {current_model}` or revert the "
                f"config to '{stored_model}'."
            )

        # Same model name, but the fastembed version changed across the
        # pooling switch AND the model is one of the affected multilingual
        # variants. Upgrades on the same side of it (0.9 -> 0.10) produce the
        # same vectors; an unparseable version still warns, to be safe.
        _POOLING_DRIFT_MODELS = {
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        }
        if (
            current_model in _POOLING_DRIFT_MODELS
            and stored_fastembed is not None
            and stored_fastembed != current_fastembed
            and (
                (stored_pooling := _uses_mean_pooling(stored_fastembed)) is None
                or stored_pooling != _uses_mean_pooling(current_fastembed)
            )
        ):
            return (
                f"fastembed version changed from {stored_fastembed} to "
                f"{current_fastembed} while using '{current_model}'. "
                "This model switched from CLS pooling to mean pooling "
                "in fastembed 0.5.2, producing incompatible embeddings. "
                "Run `vstash reindex` to re-embed the corpus with the "
                "current fastembed version, or pin fastembed to the "
                "version that created the DB."
            )

        return None

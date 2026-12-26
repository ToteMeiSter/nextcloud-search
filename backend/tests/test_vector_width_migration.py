"""A vector stock built by a 384 dimension model does not survive the open.

The vec0 column width is fixed at creation and every statement of vectors.sql
is IF NOT EXISTS, so an old width would survive every start silently and the
first 768 byte write would die on :class:`DimensionMismatch` - the reasoning
lives at :func:`findling.store.vectors._drop_foreign_width_stock`. These tests
feed ``open_vectors`` a database in the old shape and hold it to the reset:
the column is rebuilt at the width this build declares and the derived rows
are gone, while the full re-embed that repopulates them is scheduled by the
``embedding_version`` drift in the state database, not here.

The old width is written as the literal 384 on purpose: it is the width the
stock model of every release up to 1.7.x produced, and a gold value that
follows the code it guards guards nothing. The new width is asserted the same
literal way, so this file goes red on a tree where either side moves without
the migration.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path

import pytest

from findling.store.vectors import Chunk, default_extension_path, open_vectors

_OLD_WIDTH_DDL = """
CREATE VIRTUAL TABLE chunk_vectors USING vec0(embedding int8[384]);
CREATE TABLE chunks (
    chunk_id   INTEGER PRIMARY KEY,
    file_id    INTEGER NOT NULL,
    ordinal    INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL
);
"""


def _old_width_database(path: Path) -> None:
    """A vectors.db in the pre-Granite shape: an int8[384] column, one row."""
    connection = sqlite3.connect(path)
    try:
        connection.enable_load_extension(True)
        connection.load_extension(default_extension_path())
        connection.executescript(_OLD_WIDTH_DDL)
        connection.execute("INSERT INTO chunk_vectors(rowid, embedding) VALUES (1, vec_int8(zeroblob(384)))")
        connection.execute("INSERT INTO chunks VALUES (1, 4711, 0, 0, 10)")
        connection.commit()
    finally:
        connection.close()


def _declared_column(database: Path) -> str:
    connection = sqlite3.connect(database)
    try:
        row = connection.execute("SELECT sql FROM sqlite_master WHERE name = 'chunk_vectors'").fetchone()
    finally:
        connection.close()
    assert row is not None
    assert row[0] is not None
    return str(row[0])


def test_a_stock_of_the_old_width_is_reset_on_the_open(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    database = tmp_path / "vectors.db"
    _old_width_database(database)

    with caplog.at_level(logging.WARNING, logger="findling.store.vectors"):
        vectors = open_vectors(database)

    assert "int8[768]" in _declared_column(database)
    assert vectors.chunk_count() == 0
    assert vectors.vector_count() == 0
    assert "int8[384]" in caplog.text


def test_a_stock_of_the_current_width_is_left_alone(tmp_path: Path) -> None:
    database = tmp_path / "vectors.db"

    def a_vector(seed: int) -> bytes:
        raw = b""
        counter = 0
        while len(raw) < 768:
            raw += hashlib.sha256(f"width-migration:{seed}:{counter}".encode()).digest()
            counter += 1
        return raw[:768]

    first = open_vectors(database)
    assert "int8[768]" in _declared_column(database)
    first.replace_chunks(4711, [Chunk(ordinal=0, char_start=0, char_end=10, embedding=a_vector(0))])

    second = open_vectors(database)

    assert "int8[768]" in _declared_column(database)
    assert second.chunk_count() == 1
    assert second.vector_count() == 1

"""
Unit tests for store.py. The database and embedding model are faked.
These tests cover:
- plan() for new, unchanged, edited, deleted and forced files
- a first load, and a second one that embeds nothing
- edited and deleted files having all their chunks replaced or removed
- an empty docs/ folder leaving the index untouched
- search() passing the question and k through
"""

import hashlib

import numpy as np
import pytest

import embed
import store


class FakeConnection:
    """Just enough of a psycopg connection to hold the chunks table in a list."""

    def __init__(self):
        self.rows = []  # (source, content, doc_hash)
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.queries.append((sql, params))
        result = []
        if sql.startswith("SELECT") and "source, doc_hash" in sql:  # works with or without DISTINCT
            result = [(source, doc_hash) for source, _, doc_hash in self.rows]
        elif sql.startswith("DELETE"):
            self.rows = [row for row in self.rows if row[0] != params[0]]
        elif sql.startswith("INSERT"):
            source, content, _, doc_hash = params
            self.rows.append((source, content, doc_hash))
        elif sql.startswith("SELECT source, content"):
            result = [("account.md", "text", 0.9)]
        return type("Cursor", (), {"fetchall": lambda self: result})()


@pytest.fixture
def db(monkeypatch):
    conn = FakeConnection()
    monkeypatch.setattr(store, "connect", lambda: conn)
    return conn


@pytest.fixture
def embedded(monkeypatch):
    """Fake embeddings; returns every text that was embedded."""
    texts = []

    def fake_embed(parts):
        texts.extend(parts)
        return np.zeros((len(parts), 384))

    monkeypatch.setattr(embed, "embed", fake_embed)
    # with embed.override(model=FunctionModel(embed)):

    return texts


@pytest.fixture
def docs(tmp_path, monkeypatch):
    """A temporary docs folder, so the real one is not modified."""
    monkeypatch.setattr(store, "DOCS", tmp_path)
    (tmp_path / "a.md").write_text("# A\n## One\nfirst\n## Two\nsecond", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\nbee", encoding="utf-8")
    return tmp_path


def sources(db):
    return sorted(row[0] for row in db.rows)


@pytest.mark.parametrize("current, stored, force, expected", [
    ({"a": "1"}, {}, False, (["a"], [])),           # new
    ({"a": "1"}, {"a": "1"}, False, ([], [])),      # unchanged
    ({"a": "2"}, {"a": "1"}, False, (["a"], [])),   # edited
    ({}, {"a": "1"}, False, ([], ["a"])),           # deleted
    ({"a": "1"}, {"a": "1"}, True, (["a"], [])),    # forced
    ({"a": "1"}, {"a": None}, False, (["a"], [])),  # row from before doc_hash existed
])
def test_plan(current, stored, force, expected):
    assert store.plan(current, stored, force) == expected


def test_first_load_stores_every_chunk_with_the_file_hash(db, embedded, docs):
    store.load()
    assert sources(db) == ["a.md", "a.md", "b.md"]
    expected = hashlib.sha256((docs / "b.md").read_text(encoding="utf-8").encode()).hexdigest()
    assert [row[2] for row in db.rows if row[0] == "b.md"] == [expected]


def test_unchanged_files_are_not_embedded_again(db, embedded, docs):
    store.load()
    embedded.clear()
    store.load()
    assert embedded == []
    assert len(db.rows) == 3


def test_edited_file_has_all_its_chunks_replaced(db, embedded, docs):
    store.load()
    embedded.clear()
    (docs / "a.md").write_text("# A\nrewritten", encoding="utf-8")
    store.load()
    assert embedded == ["# A\n\nrewritten"]
    assert sources(db) == ["a.md", "b.md"]


def test_deleted_file_is_removed(db, embedded, docs):
    store.load()
    (docs / "a.md").unlink()
    store.load()
    assert sources(db) == ["b.md"]


def test_force_embeds_everything(db, embedded, docs):
    store.load()
    embedded.clear()
    store.load(force=True)
    assert len(embedded) == 3
    assert len(db.rows) == 3


def test_empty_docs_folder_leaves_the_index_alone(db, embedded, tmp_path, monkeypatch):
    db.rows = [("a.md", "text", "hash")]
    monkeypatch.setattr(store, "DOCS", tmp_path)
    with pytest.raises(SystemExit):
        store.load()
    assert db.rows == [("a.md", "text", "hash")]


def test_search_passes_vector_and_limit(db, embedded):
    assert store.search("question", k=2) == [("account.md", "text", 0.9)]
    sql, params = db.queries[-1]
    assert "ORDER BY embedding <=> %s LIMIT %s" in sql
    assert params[-1] == 2
    assert embedded == ["question"]
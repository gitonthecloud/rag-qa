"""
Stores embeddings in PostgreSQL.

Usage:
python src/store.py          # load changed, new and deleted files
python src/store.py --force  # load everything (use this after changing chunking or the embedding model)
"""

import argparse
import hashlib
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

import embed

DOCS = Path(__file__).resolve().parent.parent / "docs"

def connect():
    conn = psycopg.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', 5432),
        dbname=os.getenv('DB_NAME'),
        user=os.getenv('DB_USER'),
        password=os.getenv('DB_PASSWORD')
    )

    # It tells the PostgreSQL driver (psycopg2) how to handle the vector data type
    # provided by the pgvector extension.
    # It enables:
    # Python → PostgreSQL: Convert NumPy arrays into PostgreSQL vector values during insert
    # PostgreSQL → Python: Convert PostgreSQL vector values into NumPy arrays during select
    register_vector(conn)

    return conn


def plan(current: dict[str, str], stored: dict[str, str], force: bool = False):
    """Compare {file: hash} maps and return (files to index, files to delete)."""

    # if a file's current hash differs from its stored hash, it has changed.
    changed = sorted(f for f, h in current.items() if force or stored.get(f) != h)

    # previously stored files that do not exist now should be removed
    removed = sorted(set(stored) - set(current))

    return changed, removed


def load(force: bool = False):
    # calculates one hash per document
    texts = {p.name: p.read_text(encoding="utf-8") for p in DOCS.glob("*.md")}
    if not texts:
        raise SystemExit(f"No Markdown files in {DOCS}; index left unchanged")
    current = {name: hashlib.sha256(t.encode()).hexdigest() for name, t in texts.items()}

    with connect() as conn:  # one transaction
        # All chunks from the same document has identical source and doc_hash.
        # Use DISTINCT to remove duplicate rows.
        # fetchall returns a list of tuples which is then converted to a dict {file:hash,...}
        stored = dict(conn.execute("SELECT DISTINCT source, doc_hash FROM chunks").fetchall())

        changed, removed = plan(current, stored, force)
        for name in changed + removed:
            conn.execute("DELETE FROM chunks WHERE source = %s", (name,))
        for name in changed:
            parts = embed.chunk_by_headings(texts[name])
            if not parts:
                continue
            for part, vector in zip(parts, embed.embed(parts), strict=True):
                conn.execute(
                    "INSERT INTO chunks (source, content, embedding, doc_hash) VALUES (%s, %s, %s, %s)",
                    (name, part, vector, current[name]))
    print(f"Indexed: {changed or 'nothing'}; removed: {removed or 'nothing'}")


def search(question: str, k: int = 3):
    """
    Do a vector search for the specified question, returns top k results,
    ranked by similarity, from highest to lowest.
    """

    vector = embed.embed([question])[0]
    with connect() as conn:  # <=> is pgvector's cosine distance
        return conn.execute(
            "SELECT source, content, 1 - (embedding <=> %s) FROM chunks "
            "ORDER BY embedding <=> %s LIMIT %s", (vector, vector, k)).fetchall()


def create_context(search_results):
    """ reformat vector search results to a context structure for agent to use """

    sources = set()
    context = "\n\n".join(f"[{source}]\n{text}" for source, text, _ in search_results)
    for source, text, _ in search_results:
        context += (f"[{source}]\n{text}" + "\n\n")
        sources.add(source)
    return context, sorted(sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load source documents into PostgreSQL vector db.",
        epilog="Without --force, only new, changed or deleted documents are loaded."
    )
    parser.add_argument("--force",
                        action="store_true",
                        help="delete all db chunks, reload from docs")
    args = parser.parse_args()

    load(force=args.force)

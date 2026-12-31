"""Stores embeddings in PostgreSQL. Usage: python store.py  (re-loads everything in docs/)"""

import argparse
import os
from os.path import basename

import psycopg
from pgvector.psycopg import register_vector

import embed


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


def load():
    """ Embeds all documents in docs/ and store them into PostgreSQL """

    items, vectors = embed.index()
    with connect() as conn:  # one transaction: commits only if everything works

        # For a small vector db, recreating from scratch might be acceptable.
        # Large system would only add deltas, based on document hash
        conn.execute("TRUNCATE chunks")
        for (source, text), vector in zip(items, vectors, strict=False):
            conn.execute("INSERT INTO chunks (source, content, embedding) VALUES (%s, %s, %s)",
                         (source, text, vector))
    print(f"Loaded {len(items)} chunks")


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()

    if args.load:
        try:
            ans = input(f'WARNING: All {os.getenv("DB_NAME")}.chunk records will be deleted. Do you want to proceed? (Y/N)')
            if ans == 'Y':
                load()
        except KeyboardInterrupt:
            print()
            exit()
    else:
        print(f'usage: python {basename(__file__)} --load')
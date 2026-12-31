"""
Answer a question from the chunks in PostgreSQL.
Usage: python qa.py <question>
"""

import sys

import agent
from store import create_context, search


def answer(question: str) -> tuple[str, list[str]]:
    """ answers the given question using a RAG agent """

    hits = search(question)
    context, sources = create_context(hits)
    result = agent.run(f"Context:\n{context}\n\nQuestion: {question}")
    return result.output, sources

if __name__ == "__main__":
    print(answer(" ".join(sys.argv[1:]) or "Do my points expire?")[0])
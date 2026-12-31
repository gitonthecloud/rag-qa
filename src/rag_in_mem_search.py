"""Small RAG app over the Markdown files in docs/. Usage: python rag.py "your question" """
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic_ai import Agent

from chunking import chunk_by_headings

MODEL = "google:gemini-3.5-flash-lite"
INSTRUCTIONS = (
    "Answer only from the context. Cite the source file in square brackets. "
    "If the context does not contain the answer, reply exactly: I don't know."
)


@lru_cache
def embedder():
    """
    Creates a text embedding model instance using a pre-trained text embedding model
    called BAAI/bge, caches the results so that the same instance is reused throughout.
    This model produces 384-dimensional/column vectors, regardless of input text length.
    """
    from fastembed import TextEmbedding  # runs locally, so no API quota
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def embed(texts: list[str]) -> np.ndarray:
    """ Embeds given texts and returns the normalized vectors """

    # generates an embedding vector for each sentence
    # converts the embedding vectors into Python list and then to Numpy arrays
    vectors = np.array(list(embedder().embed(texts)))

    # Normalize the embedding vectors, resulting in magnitude of ~1. This is called
    # a L2 normalization.
    # The main benefit of doing this is making similarity comparison easier.
    return vectors / np.linalg.norm(    # calculate magnitude of
                        vectors,        # each sentence's embedding
                        axis=1,         # by row
                        keepdims=True   # enabling broadcasting
    )


@lru_cache
def index():
    """ Creates normalized embedding vectors for each paragraph in each document in docs """

    items = [(str(path.name), c) for path in sorted(Path("docs").glob("*.md"))
             for c in chunk_by_headings(path.read_text(encoding="utf-8"))]
    if not items:
        raise SystemExit("No Markdown files found in docs/")
    return items, embed([text for _, text in items])


def retrieve(question: str, k: int = 3) -> list[tuple[str, str, float]]:
    """
    Implements a lightweight vector search. It finds the k stored items most
    semantically similar to the question and returns each item with its similarity score.
    """

    items, vectors = index()

    # In RAG applications, cosine similarity is often used, which is defined as
    # \text{similarity}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
    # When vectors A and B are normalized, \|A\|\|B\|=1.
    # The equation simplifies to \text{similarity}(A,B)=A\cdot B.
    # Cosine similarity can now be calculated using the "@" operator (matrix multiplication
    # i.e. dot product).
    # This performs a (m,n) @ (x,), resulting in (m,)
    scores = vectors @ embed([question])[0]  # cosine similarity

    # 1. computes the indices that sorts the scores in ascending order and reverses it
    #    i.e. now the listing of similarity is highest to lowest.
    # 2. selects the first k indices i.e. first k highest scores
    # 3. for each of the selected score, create a tuple consisting of the document name,
    #    the text and the similarity score.
    return [(*items[i], float(scores[i])) for i in np.argsort(scores)[::-1][:k]]


def create_context(search_results):
    """ reformat to a context structure for agent to use """

    sources = set()
    context = "\n\n".join(f"[{source}]\n{text}" for source, text, _ in search_results)
    for source, text, _ in search_results:
        context += (f"[{source}]\n{text}" + "\n\n")
        sources.add(source)
    return context, sorted(sources)


def answer(question: str) -> str:
    """ answers the given question """

    context, sources = create_context(retrieve(question))

    # agent = Agent(MODEL, instructions=INSTRUCTIONS)
    agent = Agent('test')

    result = agent.run_sync(f"Context:\n{context}\n\nQuestion: {question}")
    print(f'usage: {result.usage}')
    return result.output

if __name__ == "__main__":
    print(answer(" ".join(sys.argv[1:]) or "Which cities are ingested?"))

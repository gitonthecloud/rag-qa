from functools import lru_cache
from pathlib import Path

import numpy as np

from chunking import chunk_by_headings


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


if __name__ == "__main__":
    pass
    # print(answer(" ".join(sys.argv[1:]) or "Which cities are ingested?"))

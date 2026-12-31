"""Fast tests: no database, embedding model or Gemini needed. Run: pytest"""

from fastapi.testclient import TestClient

import api
import chunking

client = TestClient(api.app)


def test_chunk_repeats_headings_for_each_part():
    text = "# Title\n## Sub\n\n" + "First sentence. " * 5 + "\n\n" + "Second sentence. " * 5
    chunks = chunking.chunk_by_headings(text, max_chars=100)
    assert len(chunks) == 2
    assert all(c.startswith("# Title\n## Sub\n\n") for c in chunks)


def test_chunk_resets_subheading():
    chunks = chunking.chunk_by_headings("# T\n## A\none\n## B\ntwo")
    assert chunks == ["# T\n## A\n\none", "# T\n## B\n\ntwo"]


def test_long_paragraph_is_split_at_sentences():
    parts = chunking.split_text("This is a sentence. " * 20, max_chars=100)
    assert len(parts) > 1
    assert all(len(p) <= 100 and p.endswith(".") for p in parts)


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(api, "answer", lambda q: ("Yes.", ["account.md"]))
    response = client.post("/ask", json={"question": "Do points expire?"})
    assert response.json() == {"answer": "Yes.", "sources": ["account.md"]}


def test_ask_rejects_short_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422

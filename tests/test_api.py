"""Tests for the HTTP layer. answer() is faked, so no database, model or quota."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

import api
from qa import ModelError, SearchError

client = TestClient(api.app)
QUESTION = {"question": "Do points expire?"}


@pytest.fixture(autouse=True)
def calls(monkeypatch):
    """Reset the daily counter and fake answer(); returns the questions it received."""
    received = []

    def fake_answer(question):
        received.append(question)
        return "Yes.", ["account.md"]

    # Set up api to return fake answer
    monkeypatch.setattr(api, "answer", fake_answer)

    # reset daily limit
    monkeypatch.setattr(api, "usage", {"day": date.today(), "count": 0})

    return received


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(calls):
    response = client.post("/ask", json=QUESTION)
    assert response.status_code == 200
    assert response.json() == {"answer": "Yes.", "sources": ["account.md"]}
    assert calls == ["Do points expire?"]


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "ab"},
                                  {"question": "x" * 501}, {"question": 123}])
def test_ask_rejects_invalid_input(body, calls):
    assert client.post("/ask", json=body).status_code == 422
    assert calls == []


@pytest.mark.parametrize("length", [3, 500])
def test_ask_accepts_boundary_lengths(length):
    assert client.post("/ask", json={"question": "x" * length}).status_code == 200


@pytest.mark.parametrize("error, status", [(SearchError, 503), (ModelError, 502)])
def test_ask_maps_failures_to_http_errors(monkeypatch, error, status):
    def fail(question):
        raise error("abc123")

    monkeypatch.setattr(api, "answer", fail)
    response = client.post("/ask", json=QUESTION)
    assert response.status_code == status
    assert "abc123" in response.json()["detail"]


def test_daily_limit_blocks_further_requests(calls):
    api.usage["count"] = api.MAX_DAILY_LIMIT - 1
    assert client.post("/ask", json=QUESTION).status_code == 200
    assert client.post("/ask", json=QUESTION).status_code == 429
    assert len(calls) == 1


def test_daily_limit_resets_on_a_new_day():
    api.usage.update(day=date.today() - timedelta(days=1), count=50)
    assert client.post("/ask", json=QUESTION).status_code == 200
    assert api.usage == {"day": date.today(), "count": 1}

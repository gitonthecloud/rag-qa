"""
Unit tests for qa.answer(). Search and Gemini are faked.

Checks that:
- the answer is returned with unique, sorted sources
- the prompt contains the question and each chunk, labelled with its file
- a successful request is logged once, with scores, tokens and time
- a search failure raises SearchError, with a reference matching the log
- a model failure raises ModelError, and the retrieved files are still logged
"""

import json

import pytest
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, TextPart

import qa
from agent import agent

FAKE_HITS = [("redeeming.md", "Redeem text", 0.91234),
                ("account.md", "Expiry text", 0.8),
                ("account.md", "Household text", 0.7)]


@pytest.fixture
def records(monkeypatch):
    """Collect the JSON log lines."""
    lines = []
    monkeypatch.setattr(qa.log, "info", lambda line: lines.append(json.loads(line)))
    return lines


@pytest.fixture
def prompts(monkeypatch):
    """Fake search and model; returns the prompts the model received."""
    received = []

    def fake_model(messages, info):
        received.append(messages[-1].parts[-1].content)
        return ModelResponse(parts=[TextPart("After 12 months. [account.md]")])

    monkeypatch.setattr(qa, "search", lambda question: FAKE_HITS)

    # Use this method because agent is defined at module level, not inside qa.py::answer()
    with agent.override(model=FunctionModel(fake_model)):
        yield received


def test_returns_answer_and_unique_sorted_sources(prompts, records):
    text, sources = qa.answer("Do points expire?")
    assert text == "After 12 months. [account.md]"
    assert sources == ["account.md", "redeeming.md"]


def test_prompt_contains_labelled_chunks_and_question(prompts, records):
    qa.answer("Do points expire?")
    assert "[account.md]\nExpiry text" in prompts[0]
    assert "[redeeming.md]\nRedeem text" in prompts[0]
    assert prompts[0].endswith("Question: Do points expire?")


def test_logs_a_successful_request(prompts, records):
    qa.answer("Do points expire?")
    assert len(records) == 1
    record = records[0]
    assert record["question"] == "Do points expire?"
    assert record["hits"][0] == {"source": "redeeming.md", "score": 0.912}
    assert record["answer"].startswith("After 12 months")

    # checks if the named four keys is a subset of record's key i.e. record
    # contains the named four keys
    assert {"id", "seconds", "input_tokens", "output_tokens"} <= record.keys()

    assert "error" not in record


def test_search_failure(monkeypatch, records):
    def fail(question):
        raise ConnectionError("database down")

    monkeypatch.setattr(qa, "search", fail)
    with pytest.raises(qa.SearchError) as caught:
        qa.answer("Do points expire?")
    assert str(caught.value) == records[0]["id"]
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert records[0]["error"] == "ConnectionError: database down"


def test_model_failure(monkeypatch, records):
    def fail(messages, info):
        raise TimeoutError("too slow")

    monkeypatch.setattr(qa, "search", lambda question: FAKE_HITS)
    monkeypatch.setattr(qa.agent, "MODEL", FunctionModel(fail))
    with agent.override(model=FunctionModel(fail)):
        with pytest.raises(qa.ModelError):
            qa.answer("Do points expire?")
    assert records[0]["error"] == "TimeoutError: too slow"
    assert records[0]["hits"]  # retrieval is still recorded
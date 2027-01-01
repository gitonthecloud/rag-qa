""" Web API for the RAG app. Usage: uvicorn api:app --reload --app-dir src """

from datetime import date

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from qa import ModelError, SearchError, answer

app = FastAPI(title="RAG Q&A")

usage = {"day": date.today(), "count": 0}

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Reply(BaseModel):
    answer: str
    sources: list[str]


def daily_limit():
    """ Calculates daily limit, throws exception when usage reaches 50. """

    if usage["day"] != date.today():
        usage.update(day=date.today(), count=0)
    if usage["count"] >= 50:
        raise HTTPException(429, "Daily demo limit reached")
    usage["count"] += 1


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=Reply, dependencies=[Depends(daily_limit)])
def ask(body: Question):
    try:
        text, sources = answer(body.question)
    except SearchError as exc:
        raise HTTPException(503, f"Search is unavailable (ref {exc})") from exc
    except ModelError as exc:
        raise HTTPException(502, f"The model could not answer (ref {exc})") from exc
    return Reply(answer=text, sources=sources)



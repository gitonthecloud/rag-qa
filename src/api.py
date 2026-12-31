""" Web API for the RAG app. Usage: uvicorn api:app --reload """

from fastapi import FastAPI
from pydantic import BaseModel, Field

from qa import answer

app = FastAPI(title="RAG Q&A")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Reply(BaseModel):
    answer: str
    sources: list[str]


@app.post("/ask", response_model=Reply)
def ask(body: Question):
    text, sources = answer(body.question)
    return Reply(answer=text, sources=sources)


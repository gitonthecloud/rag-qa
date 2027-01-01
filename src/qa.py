"""
Answer a question from the chunks in PostgreSQL.
Logs every attempt.

Usage: python qa.py <question>
"""

import json
import logging
import sys
import time
import uuid

import agent
from store import create_context, search

log = logging.getLogger("rag_qa")
if not log.handlers:
    log.addHandler(logging.StreamHandler())  # stderr, which is collected by hosting platform
    log.setLevel(logging.INFO)
    log.propagate = False


class SearchError(Exception):
    """Embedding or database search failed."""


class ModelError(Exception):
    """The language model call failed."""


def answer(question: str) -> tuple[str, list[str]]:
    """ answers the given question using a RAG agent """

    record = {"id": uuid.uuid4().hex[:8], "question": question}
    start = time.perf_counter()
    stage = SearchError

    try:
        hits = search(question)
        record["hits"] = [{"source": s, "score": round(float(score), 3)} for s, _, score in hits]
        stage = ModelError

        context, sources = create_context(hits)
        result = agent.run(f"Context:\n{context}\n\nQuestion: {question}")

        usage = getattr(result, 'usage', None)
        output = getattr(result, 'output', None)
        record.update(
            answer=str(output),
        #     tools=[p.tool_name for m in result.all_messages() for p in m.parts if isinstance(p, ToolCallPart)],
        #     requests=getattr(usage, 'requests', None),
            input_tokens=getattr(usage, 'input_tokens', None),
            output_tokens=getattr(usage, 'output_tokens', None)
        )

        return output, sources

    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise stage(record["id"]) from exc
    finally:
        record["seconds"] = round(time.perf_counter() - start, 2)
        log.info(json.dumps(record, ensure_ascii=False))

def run():
    ans = answer(" ".join(sys.argv[1:]) or "Do my points expire?")
    print(ans[0])

if __name__ == "__main__":
    run()
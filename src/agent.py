from pydantic_ai import Agent

MODEL = "google:gemini-3.5-flash-lite"
INSTRUCTIONS = (
    "Answer only from the context. Cite the source file in square brackets. "
    "If the context does not contain the answer, reply exactly: I don't know."
)

INSTRUCTIONS2 = (
    "Answer only from the context. Cite the source file in square brackets. "
    "If the question assumes something the context contradicts, say what is wrong "
    "and give the correct information, with its source. "
    "If the context does not contain the answer, reply exactly: I don't know."
)

agent = Agent(MODEL, instructions=INSTRUCTIONS2)

def run(prompt: str):
    return agent.run_sync(prompt)
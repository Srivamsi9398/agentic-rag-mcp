"""HTTP API: POST /ask {"question": "..."} -> answer, grounding verdict, route, trace, token usage."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .graph import ask

app = FastAPI(title="Agentic RAG over MCP")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
async def ask_endpoint(body: Ask) -> dict:
    try:
        return await ask(body.question)
    except Exception as e:   # surface API/credential problems clearly instead of a bare 500
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e

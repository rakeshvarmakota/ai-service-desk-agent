"""Web API for the service desk assistant. Start it with:  uvicorn api:app --reload"""
import os
import uuid

from anthropic import APIError
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

import tickets
from ask import answer
from security import chat_limiter, load_api_keys, rate_limited, ticket_limiter

load_dotenv()
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY is missing. Check your .env file.")
if not load_api_keys():
    raise RuntimeError("API_KEYS is missing. Add at least one key to your .env file (see .env.example).")

app = FastAPI(title="Service Desk Assistant", version="0.2.0")

# One conversation history per session. Kept in memory, so it resets when the server restarts.
sessions = {}
MAX_SESSIONS = 100


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, description="Send this back to continue a conversation")


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: list[str] = Field(description="Articles the reply actually cites")
    searched: list[str] = Field(description="Articles retrieved for the question (may include ones not used)")


@app.get("/health")
def health():
    """Used to check that the server is running."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, _client: str = Depends(rate_limited(chat_limiter))):
    """Send one employee message and get the assistant's reply. Needs an X-API-Key header."""
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in sessions and len(sessions) >= MAX_SESSIONS:
        raise HTTPException(status_code=429, detail="Too many active sessions. Try again later.")

    history = sessions.setdefault(session_id, [])
    length_before = len(history)
    try:
        reply, searched, cited = answer(request.message, history)
    except APIError:
        del history[length_before:]  # drop the half-finished turn so the next message works
        raise HTTPException(status_code=502, detail="The AI service is unavailable. Please try again.")
    return ChatResponse(session_id=session_id, reply=reply, sources=cited, searched=searched)


@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: int, _client: str = Depends(rate_limited(ticket_limiter))):
    """Look up a ticket directly, without going through the AI. Needs an X-API-Key header."""
    ticket = tickets.get_ticket(ticket_id)
    if "error" in ticket:
        raise HTTPException(status_code=404, detail=ticket["error"])
    return ticket
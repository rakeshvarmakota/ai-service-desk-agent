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
from sessions import SessionStore

load_dotenv()
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError("ANTHROPIC_API_KEY is missing. Check your .env file.")
if not load_api_keys():
    raise RuntimeError("API_KEYS is missing. Add at least one key to your .env file (see .env.example).")

app = FastAPI(title="Service Desk Assistant", version="0.3.0")

# Conversations are saved in SQLite, so they survive a restart. Each one belongs to the API key
# that started it. Set SESSIONS_DB to use a different file.
store = SessionStore()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, description="Send this back to continue a conversation. Omit it to start a new one")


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
def chat(request: ChatRequest, client: str = Depends(rate_limited(chat_limiter))):
    """Send one employee message and get the assistant's reply. Needs an X-API-Key header."""
    if request.session_id:
        history = store.load(request.session_id, client)
        if history is None:
            # Missing, expired and "belongs to another key" all give the same answer on purpose.
            raise HTTPException(status_code=404, detail="Session not found or expired. Omit session_id to start a new one.")
        session_id = request.session_id
    else:
        if not store.can_start_new(client):
            raise HTTPException(status_code=429, detail="Too many saved conversations for this key. Delete one or wait for them to expire.")
        session_id = str(uuid.uuid4())
        history = []

    try:
        reply, searched, cited = answer(request.message, history)
    except APIError:
        # Nothing was saved, so the stored conversation is still the last good one.
        raise HTTPException(status_code=502, detail="The AI service is unavailable. Please try again.")
    store.save(session_id, client, history)
    return ChatResponse(session_id=session_id, reply=reply, sources=cited, searched=searched)


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, client: str = Depends(rate_limited(chat_limiter))):
    """Delete one of your own saved conversations. Needs an X-API-Key header."""
    if not store.delete(session_id, client):
        raise HTTPException(status_code=404, detail="Session not found or expired.")


@app.get("/tickets/{ticket_id}")
def read_ticket(ticket_id: int, _client: str = Depends(rate_limited(ticket_limiter))):
    """Look up a ticket directly, without going through the AI. Needs an X-API-Key header."""
    ticket = tickets.get_ticket(ticket_id)
    if "error" in ticket:
        raise HTTPException(status_code=404, detail=ticket["error"])
    return ticket
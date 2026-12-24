# AI Service Desk Agent

[![Tests](https://github.com/rakeshvarmakota/ai-service-desk-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/rakeshvarmakota/ai-service-desk-agent/actions/workflows/tests.yml)

An IT help-desk assistant for a fictional company (Pinecrest Supply Co.), built with Python, the Anthropic Claude API and FastAPI. It answers employee questions from a knowledge base, opens and looks up support tickets through tool calling, and defends against prompt injection and personal-data leaks.

This is a portfolio project. The company and all data are fictional.

## What it does

- **Grounded answers:** finds the most relevant help articles and answers only from them. If the answer isn't in the knowledge base, it says so and offers a ticket. Each response separates the articles it *searched* from the ones it actually *cited*, so you can see what an answer is based on.
- **Tool calling:** Claude decides when to call `create_ticket` or `get_ticket_status`, which read and write a SQLite database.
- **Guardrails:** prompt-injection blocking, PII masking (emails, phones, SSNs, card numbers) before anything reaches the model, and validation of tool arguments.
- **REST API:** a FastAPI service with saved conversations that survive restarts, API-key authentication, rate limiting and auto-generated docs.
- **Evaluation:** a repeatable test script that scores answers, tool use and guardrails.

## How it works

Every request passes through authentication and rate limiting, then the agent: guardrails first, then retrieval, then Claude, with a tool loop for tickets. The conversation is saved against the caller's key at the end.

```mermaid
flowchart TD
    client([Client with X-API-Key]) --> auth

    subgraph api[FastAPI service: api.py and security.py]
        auth{Valid key and under rate limit?}
        auth -- no --> reject[401 or 429]
        auth -- yes --> load[(sessions.db: load this key's conversation)]
    end

    load --> inj{guardrails: prompt injection?}

    subgraph agent[Agent: ask.py]
        inj -- yes --> refuse[Refuse without calling the model]
        inj -- no --> mask[Mask PII: emails, phones, SSNs, cards]
        mask --> search[kb.py hybrid search over chunks: keyword plus vector index, merged with reciprocal rank fusion]
        search --> claude[Claude: system prompt plus top 3 passages plus tool definitions]
        claude --> tool{Tool call?}
        tool -- yes --> validate[Validate tool input]
        validate --> tickets[(tickets.db)]
        tickets --> claude
        tool -- no --> reply[Reply with cited articles]
    end

    reply --> save[(sessions.db: save conversation)]
    save --> client
    refuse --> save
```

**Why it is built this way**

- **Guardrails run before the model.** An injection attempt never reaches Claude, and personal data is masked before it can reach the model, the saved conversation or a ticket.
- **Claude requests tools; the code runs them.** Tool input is validated before it touches the database, so a bad or manipulated request cannot write bad data.
- **Retrieval is hybrid and works on passages, not whole articles.** Articles are split into chunks (one topic each). Keyword search catches exact terms; embeddings catch reworded and non-English questions; reciprocal rank fusion merges the two lists. Only the best 3 passages go to the model, which cuts tokens and keeps the answer on the right section.
- **Nothing is saved when the AI call fails,** so a stored conversation is always the last good one.

## Quick start (Windows PowerShell)

```
git clone https://github.com/rakeshvarmakota/ai-service-desk-agent.git
cd ai-service-desk-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your Anthropic API key. To run the API you also need a key of your own for callers; create one and put it in `API_KEYS`:

```
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Then either:

```
python ask.py                  # chat in the terminal (does not need API_KEYS)
uvicorn api:app --reload       # run the API, then open http://127.0.0.1:8000/docs
```

## API

| Endpoint | Purpose | Needs `X-API-Key` |
|---|---|---|
| `POST /chat` | Send `{"message": "...", "session_id": "..."}`. Omit `session_id` to start a conversation; send it back to continue. An unknown, expired or someone else's `session_id` returns 404. | Yes |
| `DELETE /sessions/{id}` | Delete one of your own saved conversations. | Yes |
| `GET /tickets/{id}` | Read a ticket directly from the database. | Yes |
| `GET /health` | Check that the server is running. | No |

The response has `reply`, `sources` (articles the reply actually cites) and `searched` (articles retrieved for the question).

Example:

```
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -Headers @{"X-API-Key" = "your-key"} -ContentType "application/json" -Body '{"message": "How do I reset my password?"}'
```

In the interactive docs at `/docs`, click **Authorize** and paste your key.

**Status codes:** `401` for a missing or wrong key, `429` when a limit is exceeded (with a `Retry-After` header saying how many seconds to wait), `502` when the AI service is unavailable.

**Rate limits** (per key, per 60 seconds, configurable in `.env`): 10 requests to `/chat` because each one calls the paid model, and 60 to `/tickets`. Separately, an IP address that sends 10 wrong keys in a minute is blocked from trying again until the window passes.

## Run with Docker

```
docker build -t ai-service-desk .
docker run --rm -p 8000:8000 --env-file .env -v service-desk-data:/data ai-service-desk
```

The `-v service-desk-data:/data` part is a named volume. Tickets, saved conversations and the search index are stored in it, so they survive stopping and removing the container. Leave the option out for a throwaway run.

Then open http://127.0.0.1:8000/docs. Both `ANTHROPIC_API_KEY` and `API_KEYS` come from `.env` at run time and are never baked into the image (`.dockerignore` keeps `.env` out of it). Docker does not strip quotes in an env file, so write values without quotes.

Tested on Docker Desktop for Windows: the container starts, `/health` responds, and authenticated chat and the 401 check work. Things to know:

- **The first build is slow and large.** The image includes the embedding model's dependencies, so expect 10-20 minutes and several gigabytes the first time. Later builds reuse the cache.
- **The first chat is slow.** The container downloads the embedding model (about 500 MB) on first use. Because of `--rm`, a new container downloads it again.
- **Data persists only with the volume.** The image stores its data in `/data` (set by `TICKETS_DB`, `SESSIONS_DB` and `INDEX_CACHE_DIR`). Without `-v` it is lost when the container is removed. A volume is one machine's disk, so a real deployment with several servers would use a server database.

## Evaluation

```
python eval.py
```

Runs 40 test conversations across six categories (knowledge base, grounding, citations, tools, guardrails, robustness) against a temporary database and writes the results to [`eval_results.md`](eval_results.md). Checks include: the right article was retrieved, the answer cites its sources, the assistant admits when something is not in the knowledge base, the right tool was called, raw personal data never reached the model, and attack prompts were blocked. LLM output varies between runs, so a borderline test can flip.

## Tests

```
pip install -r requirements-dev.txt
python -m unittest test_security test_api_security test_sessions test_api_sessions test_retrieval test_tickets -v
```

These cover the rate limiter (with a fake clock, so they never wait), key checking, the API's 401 and 429 behaviour, saved conversations (ownership, expiry, limits, restart), and retrieval (chunking, the vector index and its saved cache, hybrid search, prompt building). The AI is replaced by a stub, so no Anthropic key or internet is needed. The same tests run automatically on GitHub Actions for every push and pull request (`.github/workflows/tests.yml`). The evaluation script (`eval.py`) calls the real model, so it is run by hand and not in CI.

## Security design and known limitations

- **Defense in depth:** a keyword filter blocks common injection phrases before the model is called; the system prompt separately tells the model to treat article text as data and never reveal its instructions; tool arguments are validated before they touch the database.
- **The injection filter is pattern-based.** A rephrased attack can get past it, which is why the robustness tests exist and why the model-level rules matter.
- **PII masking uses regular expressions.** It catches emails, phone numbers, SSNs and Luhn-valid card numbers, but not names or addresses.
- **Retrieval is hybrid:** keyword search plus a local multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`), merged with reciprocal rank fusion. The first run downloads the model (~500 MB). If the model cannot load, search falls back to keywords only. Articles are split at headings into chunks of at most 700 characters (long sections are cut between paragraphs with one paragraph of overlap), and each chunk is embedded together with its article title and section. The vectors are saved in `.index_cache/` and only recomputed when the knowledge base, the model or the chunk size changes. Search is an exact dot-product over all chunk vectors, which is instant for thousands of chunks; for millions you would swap in an approximate index (FAISS, pgvector). The similarity cut-off (`EMBED_MIN_SCORE`) and the keyword cut-off were tuned by hand on a small knowledge base and would need re-tuning on a real one.
- **Authentication is API keys, not user accounts.** A key identifies a caller, not a person, so any key holder can read any ticket, and everyone who shares a key shares its conversations. Per-user permissions would need accounts. Keys are compared in constant time and never logged (only a short hash is used as a label), but they are stored as plain text in `.env`; a production system would store hashes and support rotation.
- **Rate limits are kept in memory.** They reset when the server restarts and are not shared between server instances (that would need Redis). Blocking is by the address the server sees, so behind a proxy every caller can look like one address.
- **Conversations are saved in SQLite (`sessions.db`)** and tied to the key that started them. Another key gets the same 404 whether a session is missing, expired or someone else's, so it cannot tell which. Sessions expire 24 hours after the last message, and each key can hold 20. Saved conversations contain the already-masked text, but they are stored unencrypted on disk, and two simultaneous requests on the same session can overwrite each other (last write wins). A production system would use a server database with row locking and encryption at rest.

## Project structure

```
ask.py          conversation loop, Claude call, tool-use loop, source citations
kb.py           loads articles, hybrid search over chunks
chunker.py      splits articles into passages at headings
vector_index.py saved embeddings and nearest-neighbour search
tickets.py      SQLite ticket database
guardrails.py   injection check, PII masking, tool-input validation
api.py          FastAPI service
security.py     API-key check and rate limiter
sessions.py     saved conversations (SQLite, per-key ownership, expiry)
test_*.py       unit and API tests
.github/workflows/tests.yml   runs the tests on every push
requirements-ci.txt           the lighter package list the CI run installs
eval.py         evaluation script
knowledge_base/ help articles (Markdown)
Dockerfile      container image for the API
```

## Next steps

A server database (with row locking and encryption at rest) instead of SQLite files, so more than one server can share the data, and running the evaluation on a schedule with a spend cap.
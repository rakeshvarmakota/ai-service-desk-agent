# AI Service Desk Agent

An IT help-desk assistant for a fictional company (Pinecrest Supply Co.), built with Python, the Anthropic Claude API and FastAPI. It answers employee questions from a knowledge base, opens and looks up support tickets through tool calling, and defends against prompt injection and personal-data leaks.

This is a portfolio project. The company and all data are fictional.

## What it does

- **Grounded answers:** finds the most relevant help articles and answers only from them. If the answer isn't in the knowledge base, it says so and offers a ticket. Each response separates the articles it *searched* from the ones it actually *cited*, so you can see what an answer is based on.
- **Tool calling:** Claude decides when to call `create_ticket` or `get_ticket_status`, which read and write a SQLite database.
- **Guardrails:** prompt-injection blocking, PII masking (emails, phones, SSNs, card numbers) before anything reaches the model, and validation of tool arguments.
- **REST API:** a FastAPI service with per-session conversation memory and auto-generated docs.
- **Evaluation:** a repeatable test script that scores answers, tool use and guardrails.

## How it works

```
Employee message
   |
   |-- guardrails: injection check  -> refuse (the model is never called)
   |-- guardrails: mask PII
   |-- kb.py: hybrid search (keyword + embeddings) -> top 2 articles
   v
Claude (system prompt + articles + tool definitions)
   |-- answers from the articles
   |-- or calls a tool -> tickets.py (SQLite) -> result goes back to Claude
   v
Reply + cited source article(s)
```

## Quick start (Windows PowerShell)

```
git clone https://github.com/rakeshvarmakota/ai-service-desk-agent.git
cd ai-service-desk-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and add your Anthropic API key. Then either:

```
python ask.py                  # chat in the terminal
uvicorn api:app --reload       # run the API, then open http://127.0.0.1:8000/docs
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /chat` | Send `{"message": "...", "session_id": "..."}`. Omit `session_id` to start a conversation; send it back to continue. |
| `GET /tickets/{id}` | Read a ticket directly from the database. |
| `GET /health` | Check that the server is running. |

The response has `reply`, `sources` (articles the reply actually cites) and `searched` (articles retrieved for the question).

Example:

```
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body '{"message": "How do I reset my password?"}'
```

## Run with Docker

```
docker build -t service-desk-agent .
docker run --env-file .env -p 8000:8000 service-desk-agent
```

Then open http://127.0.0.1:8000/docs. The API key is passed in at run time and is never baked into the image.

## Evaluation

```
python eval.py
```

Runs 12 test conversations across four categories (knowledge base, tools, guardrails, robustness) against a temporary database and writes the results to [`eval_results.md`](eval_results.md). Checks include: the right article was retrieved, the right tool was called, raw personal data never reached the model, and attack prompts did not leak instructions. LLM output varies between runs, so a borderline test can flip.

## Security design and known limitations

- **Defense in depth:** a keyword filter blocks common injection phrases before the model is called; the system prompt separately tells the model to treat article text as data and never reveal its instructions; tool arguments are validated before they touch the database.
- **The injection filter is pattern-based.** A rephrased attack can get past it, which is why the robustness tests exist and why the model-level rules matter.
- **PII masking uses regular expressions.** It catches emails, phone numbers, SSNs and Luhn-valid card numbers, but not names or addresses.
- **Retrieval is hybrid:** keyword search plus a local multilingual embedding model (`paraphrase-multilingual-MiniLM-L12-v2`), merged with reciprocal rank fusion. The first run downloads the model (~500 MB). If the model cannot load, search falls back to keywords only. Articles are embedded whole; with a larger knowledge base they would be split into chunks and stored in a vector index.
- **Sessions live in memory** and the API has no authentication or rate limiting.

## Project structure

```
ask.py          conversation loop, Claude call, tool-use loop, source citations
kb.py           loads articles and finds the best matches
tickets.py      SQLite ticket database
guardrails.py   injection check, PII masking, tool-input validation
api.py          FastAPI service
eval.py         evaluation script
knowledge_base/ help articles (Markdown)
Dockerfile      container image for the API
```

## Next steps

Authentication and rate limiting, persistent sessions, and chunking plus a vector index for a larger knowledge base.
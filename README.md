# Support Assistant

A customer-support assistant for an online store, built with LangGraph and FastAPI. It answers policy questions from a small knowledge base, looks up orders with tools, and asks a human to approve every refund before it is issued.

**Live demo:** https://support-assistant-i4k8.onrender.com/docs (interactive API page)

> The demo runs on a free instance. It sleeps after 15 minutes without traffic, so the first request can take about a minute, and the first question is slower still because the embedding model is downloaded. The demo has per-visitor and daily request limits (see [Limitations](#limitations)).

## What it does

- **Routes** each message to one of three paths: store policy questions (FAQ), order questions, or out of scope (polite refusal).
- **FAQ path (agentic RAG):** retrieve documents, grade their relevance, rewrite the query and retry (at most twice), then answer from the documents or fall back to a human hand-off.
- **Order path (tool-calling agent):** order status lookup and a refund calculation tool.
- **Human approval:** the refund tool pauses the graph with `interrupt()`. Nothing is issued until a human sends `approve` or `reject`.
- **Memory:** each conversation is a thread, saved in SQLite, so threads and pending approvals survive a server restart.
- **Streaming:** answers can be streamed token by token over Server-Sent Events (SSE).

## Architecture

```
                         +--> retrieve --> grade --+--> generate --> END
                         |        ^                |
START --> router --------+        +-- rewrite <----+--> fallback --> END
                         |                (max 2 retries)
                         +--> agent <--> tools (order status, refund + approval pause)
                         |
                         +--> refuse --> END
```

| Part | Choice |
| --- | --- |
| Orchestration | LangGraph `StateGraph`, conditional edges, a retry counter in the state |
| Model API | Groq (OpenAI-compatible endpoint), `openai/gpt-oss` models |
| Retrieval | Local embeddings with `fastembed` (no PyTorch), cosine similarity, top 2 |
| State and memory | LangGraph SQLite checkpointer, one `thread_id` per conversation |
| API | FastAPI, plain `def` endpoints (run in FastAPI's thread pool) |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export GROQ_API_KEY="your_key_here"      # never commit a real key
uvicorn app.main:app
```

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | none (required) | Model API key |
| `CHECKPOINT_DB` | `checkpoints.db` | SQLite file for saved conversations |
| `PER_IP_LIMIT` | `6` | Requests per visitor per minute |
| `DAILY_LIMIT` | `25` | Chat requests per UTC day for the whole app (protects the free model quota) |
| `STREAM_DELAY` | `0` | Seconds to pause between streamed tokens (demo only) |

Run with Docker:

```bash
export GROQ_API_KEY="your_key_here"
docker compose up --build        # serves on http://localhost:8000
```

The database and the embedding model cache are stored on a named volume, so conversations survive a container restart.

Run the tests (no real API key is needed; the tests use a dummy key and never call the model. The first run downloads the embedding model, so it needs network access once):

```bash
pip install -r requirements-dev.txt
pytest -q
```

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness check |
| `POST /chat` | Send a message. Returns `done` with an answer, or `needs_approval` with the refund details |
| `POST /resume` | Send `approve` or `reject` for a pending refund |
| `POST /chat/stream` | Same as `/chat`, streamed as SSE events (`token`, `approval`, `done`, `error`) |
| `POST /resume/stream` | Same as `/resume`, streamed |

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-1", "message": "Refund an item priced 100 with a 20% discount"}'
# {"status":"needs_approval","payload":{"action":"refund","price":100.0,"discount_percent":20.0}}

curl -X POST http://127.0.0.1:8000/resume -H "Content-Type: application/json" \
  -d '{"thread_id": "demo-1", "decision": "approve"}'
```

Error behaviour: invalid input returns `422`; sending a new message while an approval is pending, or resuming a thread with nothing pending, returns `409`; model failures return `429` or `502` with a generic message and the full traceback in the server log.

## Evaluation

Test set: 28 questions over 10 policy documents (direct, paraphrased, two-document, not-in-the-documents and adversarial cases).

| Retriever | recall@2 (24 answerable questions) | End-to-end pass |
| --- | --- | --- |
| BM25, default whitespace tokenizer | 0.40 | not run |
| BM25, lowercase + punctuation + stemming | 0.83 | not run |
| Local embeddings (`fastembed`, `BAAI/bge-small-en-v1.5`) | 1.00 | not run |

The BM25 numbers were measured on the ten policy documents with `k=2`. The remaining misses with the custom tokenizer were paraphrases ("send stuff back", "I want my money back"), which is the case embeddings are meant to fix. With embeddings, recall@2 on the same questions was 1.00. Read that with care: the set is small, I wrote both the documents and the questions, and I used the BM25 misses while building it, so it shows that embeddings fix the paraphrase failures, not that retrieval is solved. A larger and less tidy knowledge base would need a bigger test set (and probably hybrid search or a reranker).

The retrieval scores are reproducible without any API calls: `python eval_retrieval.py`.

## Concurrency

Model calls use the synchronous LangChain API, and the endpoints are plain `def` functions, so FastAPI runs each request in its thread pool. A load test with a simulated 0.5 s model call:

| Setup | Requests | Total time |
| --- | --- | --- |
| `async def` + awaited async call | 100 at once | 1.4 s |
| plain `def` + blocking call (this app) | 100 at once | 2.0 s |
| `async def` + `ainvoke` over a graph with sync nodes | 100 at once | 4.7 s |
| `async def` + blocking call | 20 at once | 10.1 s |

A blocking call inside `async def` freezes the event loop for every user, while the same call in a plain `def` only occupies one pool thread. Moving to full async (async nodes, `ainvoke`/`astream`, an async checkpointer) is a possible scaling step.

## What failed and how I fixed it

1. **Retrieval missed the right document.** "What is the store's return policy..." did not retrieve the Returns document. BM25's default tokenizer splits on whitespace only, so `return?`, `returned` and `Returns:` were three different words. A custom tokenizer (lowercase, strip punctuation, drop common words, simple stemming) raised recall@2 from 0.40 to 0.83. Lesson: check each stage separately; a grader cannot find a document that was never retrieved.
2. **The grader accepted a related but wrong document.** A question about returns kept the "damaged items" document. The prompt now asks for a document that directly answers the question, and the grader output is restricted to `yes`/`no`.
3. **The rewrite step made the question harder than the documents could answer.** It added sub-questions (steps, eligibility) that the knowledge base did not cover, so everything was rejected. The rewrite prompt now asks for a short keyword query with the same meaning.
4. **The agent assumed a refund discount of 0.** The prompt and tool description now require the customer to state both price and discount, and the human approval step shows the exact values before anything happens.
5. **A pending-approval check treated a crashed run as a paused one.** `get_state().next` is non-empty in both cases. The check now looks at `task.interrupts`, which is only set for a real pause.
6. **Errors were hidden.** A catch-all handler returned only the exception name. The server now logs the full traceback and returns a generic message to the client.
7. **Dependency conflict on an Intel Mac.** The latest `transformers` needs a newer PyTorch than the last one available for Intel Macs. I replaced the sentence-transformers stack with `fastembed` (ONNX), which also keeps the Docker image small.
8. **Rate limits.** The free tier allows about 100 requests per model per day, and one question uses several model calls. I reduced the calls per question: the grader now judges all retrieved documents in one call instead of one call each, `reasoning_effort` is set to `low`, and identical prompts are served from an in-memory cache. Testing uses retrieval-only checks and tests that never call the model. For the public demo, a per-visitor limit and a daily cap keep one visitor from using up the quota for everyone.

## Limitations

- The knowledge base is ten short, hand-written documents; order data is mocked in code.
- Refund approval is a single yes/no; there is no edit-and-approve option.
- One server process with SQLite. Several instances would need a shared database such as Postgres.
- Free-tier model limits restrict how much live testing is possible in a day. The public demo caps requests per visitor and per day, so it can refuse requests when the cap is reached.
- On the free host the disk is wiped when the instance restarts or sleeps, so saved conversations do not survive there. Locally, and with a volume, they do.
- The cache and the request counters are in memory: they reset on restart and are not shared between instances.
- The per-visitor limit uses the `X-Forwarded-For` header, which a client can fake. It is a demo safeguard, not real abuse protection.

## Next steps

- [x] Tests for validation, routing, the retry cap, refund approve and reject, and request limits
- [x] Grade all retrieved documents in one model call
- [x] Dockerfile and `docker compose` with the database on a volume
- [x] Deploy and add the live URL
- [x] Measure end-to-end answer quality (run the 28 questions through the live API) and latency
- [x] Tests of the full graph with a fake language model
- [ ] Persistent database (for example Postgres) for the hosted version

## Project layout

```
app/
  docs.py      knowledge base and retriever
  tools.py     order status and refund tools (refund pauses for approval)
  graph.py     state, nodes and build_graph(checkpointer)
  main.py      FastAPI app: /chat, /resume, streaming endpoints
tests/
  conftest.py
  test_validation.py
  test_logic.py       routing functions and document picking
  test_refund.py      refund pause, approve and reject
  test_limits.py      request limits
  rag_cases.py        28 retrieval test questions
eval_retrieval.py     recall@2 for the retriever (no API calls)
Dockerfile
docker-compose.yml
requirements.txt
requirements-dev.txt
```

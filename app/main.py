import os
from typing import Literal
from pydantic import BaseModel, Field
from app.graph import build_graph
from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from langchain_core.messages import HumanMessage
import json
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk
import os
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

import time
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from fastapi import Depends, Request

app = FastAPI()
PER_IP_LIMIT = int(os.environ.get("PER_IP_LIMIT", "6"))   # requests per window
PER_IP_WINDOW = 60                                         # seconds
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "25"))     # chat requests per UTC day

_lock = threading.Lock()
_hits = defaultdict(deque)
_daily = {"day": None, "count": 0}


def client_ip(request: Request) -> str:
    # behind a host's proxy the real address is in this header
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_limits(request: Request):
    now = time.time()
    ip = client_ip(request)
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > PER_IP_WINDOW:
            q.popleft()
        if len(q) >= PER_IP_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please wait a minute.",
                headers={"Retry-After": str(PER_IP_WINDOW)},
            )
        today = datetime.now(timezone.utc).date().isoformat()
        if _daily["day"] != today:
            _daily.update(day=today, count=0)
        if _daily["count"] >= DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Daily demo limit reached. Please try again tomorrow.",
            )
        q.append(now)
        _daily["count"] += 1

class ChatRequest(BaseModel):
    thread_id: str
    message: str = Field(min_length=1, max_length=500)


class ResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["approve", "reject"]   


 
DB_PATH = os.environ.get("CHECKPOINT_DB", "checkpoints.db")
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
graph = build_graph(SqliteSaver(conn))

 
def to_response(out: dict) -> dict:
    if out.get("__interrupt__"):
        return {"status": "needs_approval", "payload": out["__interrupt__"][0].value}
    return {"status": "done", "answer": out["messages"][-1].content}


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


@app.get("/health")
def health_check():
    return {"status": "ok"}

def has_pending_approval(cfg: dict) -> bool:
    snapshot = graph.get_state(cfg)
     
    return any(task.interrupts for task in snapshot.tasks)

@app.post("/chat", dependencies=[Depends(check_limits)])
def chat(request: ChatRequest):
    cfg = config_for(request.thread_id)
    if has_pending_approval(cfg):
        raise HTTPException(status_code=409, detail="An approval is pending for this thread; call /resume first")
    try:
        out = graph.invoke({"messages": [HumanMessage(request.message)]},
                           config=cfg)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model call failed: {type(e).__name__}")

    return to_response(out)

@app.post("/resume", dependencies=[Depends(check_limits)])
def resume(request: ResumeRequest):
    cfg = config_for(request.thread_id)
    if not has_pending_approval(cfg):        # nothing is waiting on this thread
        raise HTTPException(status_code=409, detail="No pending approval for this thread")
    try:
        out = graph.invoke(Command(resume=request.decision), config=cfg)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model call failed: {type(e).__name__}")
    return to_response(out)


STREAM_NODES = {"generate", "agent"}        # nodes whose model tokens the user should see
FIXED_NODES  = {"refuse", "fallback"}       # nodes that return a ready-made message



def sse(event: str, data: dict) -> str:
    return f"event: {event}\n data: {json.dumps(data)} \n\n"


import os, time

STREAM_DELAY = float(os.environ.get("STREAM_DELAY", "0"))   # seconds; 0 means no delay

def stream_events(graph_input, cfg):
    try:
        for mode, chunk in graph.stream(graph_input, config=cfg, stream_mode=["messages", "updates"]):
            if mode == "messages":
                msg, meta = chunk

                if (meta.get("langgraph_node") in STREAM_NODES
                        and isinstance(msg, AIMessageChunk)

                        and msg.content and not msg.tool_call_chunks):

                    yield sse("token", {"text": msg.content})
                    if STREAM_DELAY:
                        time.sleep(STREAM_DELAY)

            elif mode == "updates":
                if "__interrupt__" in chunk:
                    yield sse("approval", {"payload": chunk["__interrupt__"][0].value})
                else:
                    for node, update in chunk.items():
                        if node in FIXED_NODES and update:
                            yield sse("token", {"text": update["messages"][-1].content})
        yield sse("done", {})

    except Exception:
        logger.exception("stream failed")
        yield sse("error", {"message": "Something went wrong, please try again"})

HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

@app.post("/chat/stream", dependencies=[Depends(check_limits)])
def chat_stream(request: ChatRequest):
    cfg = config_for(request.thread_id)
    if has_pending_approval(cfg):
        raise HTTPException(409, "An approval is pending for this thread; call /resume first")

    return StreamingResponse(stream_events({"messages": [HumanMessage(request.message)]}, cfg),
                             media_type="text/event-stream", headers=HEADERS)

@app.post("/resume/stream", dependencies=[Depends(check_limits)])
def resume_stream(request: ResumeRequest):
    cfg = config_for(request.thread_id)
    if not has_pending_approval(cfg):
        raise HTTPException(409, "No pending approval for this thread")
    return StreamingResponse(stream_events(Command(resume=request.decision), cfg),
                             media_type="text/event-stream", headers=HEADERS)
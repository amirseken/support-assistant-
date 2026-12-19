import asyncio, time, warnings
warnings.filterwarnings("ignore")
from typing import TypedDict
from fastapi import FastAPI
from langgraph.graph import StateGraph, START, END

class S(TypedDict):
    q: str
    a: str

def sync_node(s):                 # like llm.invoke(): blocks for the whole model call
    time.sleep(0.5) 
    return {"a": "ok"}

async def async_node(s):          # like await llm.ainvoke(): yields control while waiting
    await asyncio.sleep(0.5)
    return {"a": "ok"}

def build(node):
    b = StateGraph(S) 

    b.add_node("n", node)
    b.add_edge(START, "n")
    b.add_edge("n", END)

    return b.compile()

g_sync, g_async = build(sync_node), build(async_node)

app = FastAPI()

@app.get("/def_sync")              # plain def  + blocking call  -> FastAPI uses its thread pool
def e1(): 
    return g_sync.invoke({"q": "x"})

@app.get("/async_blocking")        # async def  + blocking call  -> blocks the event loop (the mistake)
async def e2(): 
    return g_sync.invoke({"q": "x"})
    
@app.get("/async_await")           # async def  + awaited async call -> true async
async def e3(): 
    return await g_async.ainvoke({"q": "x"})

@app.get("/async_syncnode")        # async def  + ainvoke on a graph whose node is sync
async def e4(): 
    return await g_sync.ainvoke({"q": "x"})

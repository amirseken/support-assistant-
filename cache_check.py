import time
from langgraph.checkpoint.memory import MemorySaver
from app.graph import build_graph

graph = build_graph(MemorySaver())
q = "How long do I have to return an item?"

for i in range(2):
    start = time.time()
    graph.invoke({"messages": [("user", q)]}, {"configurable": {"thread_id": f"x{i}"}})
    print(f"run {i + 1}: {time.time() - start:.2f}s")
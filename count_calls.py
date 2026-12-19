from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import MemorySaver

from app.graph import build_graph


class CallCounter(BaseCallbackHandler):
    def __init__(self):
        self.n = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.n += 1


QUESTIONS = [
    "How long do I have to return an item?",
    "Can I send stuff back?",
    "Where is order 123?",
]

graph = build_graph(MemorySaver())

for i, q in enumerate(QUESTIONS):
    counter = CallCounter()
    cfg = {"configurable": {"thread_id": f"c{i}"}, "callbacks": [counter]}
    graph.invoke({"messages": [("user", q)]}, cfg)
    print(f"{counter.n} LLM calls  <-  {q}")
import os
from app.docs import retriever
from langchain_openai import ChatOpenAI
from typing import Literal, TypedDict, Annotated
from pydantic import BaseModel, Field

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
 
from langgraph.types import interrupt, Command
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition, ToolNode
from langgraph.errors import GraphRecursionError
from langgraph.graph.message import add_messages

from app.tools import tools
 
from dotenv import load_dotenv
load_dotenv()          
# state
class State(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    docs: list[str]
    rewrites: int
    query: str


set_llm_cache(InMemoryCache())

def make_llm(model: str):
    return ChatOpenAI(
        model=model,
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
        max_retries=5,          # retries a 429 with a delay instead of failing immediately
        reasoning_effort="low",
    )

llm_big  = make_llm("openai/gpt-oss-20b")   # router and grader
llm_main = make_llm("openai/gpt-oss-20b")    # rewrite, generate, order agent

llm_with_tools = llm_main.bind_tools(tools)

#RAG Agent

class RouteDecision(BaseModel):
    """Classify the customer's message."""
    route: Literal["faq", "order", "other"] = Field(
        description="faq: store policies (returns, shipping, payment). "
                    "order: status or refund of a specific order. "
                    "other: anything unrelated to the store.")

router_llm = llm_big.with_structured_output(RouteDecision)
# router Node
def format_history(messages, n=4, max_chars=300):
    lines = []
    for m in messages[-n:]:
        role = {"human": "user", "ai": "assistant"}.get(m.type)
        if role is None or not m.content:      # skip tool messages and empty tool-call messages
            continue
        lines.append(f"{role}: {m.content[:max_chars]}")
    return "\n".join(lines)

def router(state: State):
    messages = state["messages"]
    latest = messages[-1].content
    decision = router_llm.invoke(
        "Classify the LATEST user message for an online store. "
        "Use the earlier messages only for context.\n\n"
        f"Conversation:\n{format_history(messages)}\n\n"
        f"Latest message: {latest}"
    )
    return {"route": decision.route, "query": latest, "rewrites": 0, "docs": []}

# router
def route_after_router(state: State):
    if state["route"] == "faq":
        return "retrieve"
    elif state["route"] == "order":
        return "agent"
    else:
        return "refuse"

#refuse node
def refuse(state: State):
    return {"messages": [AIMessage(
        "Sorry, I can only help with store questions: policies, shipping, returns and orders.")]}

 
#retrieve node
def retrieve(state: State):
    question = state["query"]
    documents = retriever.invoke(question)    
    
    print(f"[retrieve] {len(documents)} docs for: {question}")
    return {"docs": documents }

#grade node
class Grade(BaseModel):
    """Relevance check for one retrieved document."""
    relevant: Literal["yes", "no"] = Field(description="'yes' only if the document directly answers the question, 'no' if it only covers a related topic")

class BatchGrade(BaseModel):
    """Which retrieved documents are relevant to the question."""
    relevant_ids: list[int] = Field(
        description="Numbers of the documents that directly answer the question, or the main part of it. "
                    "Empty list if none do."
    )
#grader_llm = llm_big.with_structured_output(Grade)
grader_batch_llm = llm_big.with_structured_output(BatchGrade)

def pick_docs(docs, ids):
    """Keep only the docs whose 1-based number is in ids."""
    wanted = set(ids)
    return [d for i, d in enumerate(docs, start=1) if i in wanted]

'''
def grade(state: State):
    question = state["query"]

    relevant_docs = []
    
    for doc in state["docs"]:
        result = grader_llm.invoke(
                f"You are grading whether a document is relevant to a question.\n\n"
                f"Question: {question}\n\n"
                f"Document: {doc.page_content}\n\n"
                f"Mark 'yes' if the document answers the question or the main part of it. "
                "A document about a related but different topic is 'no'."
        )
        if result.relevant.strip().lower() == "yes":
                relevant_docs.append(doc)
        print(f"   grade: {result.relevant} | {doc.page_content[:40]}")

    print(f"[grade] kept {len(relevant_docs)} of {len(state['docs'])} docs")
    return {"docs": relevant_docs}

'''

def grade(state: State):
    question = state["query"]
    docs = state["docs"]

    if not docs:
        return {"docs": []}

    numbered = "\n\n".join(
        f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, start=1)
    )
    result = grader_batch_llm.invoke(
        "You are grading retrieved documents for a question.\n\n"
        f"Question: {question}\n\n"
        f"Documents:\n{numbered}\n\n"
        "Return the numbers of the documents that answer the question or the main part of it. "
        "A document about a related but different topic does not count. "
        "Return an empty list if none are relevant."
    )

    relevant_docs = pick_docs(docs, result.relevant_ids)
    print(f"[grade] kept {len(relevant_docs)} of {len(docs)} docs | ids={result.relevant_ids}")
    return {"docs": relevant_docs}

 
MAX_RETRIES = 2

#router
def route_after_grade(state: State):
    if state["docs"]:                    # something relevant survived grading
        return "generate"
    if state["rewrites"] >= MAX_RETRIES:       # nothing relevant, and no retries left
        return "fallback"
    return "rewrite"    
    
#rewrite node
def rewrite(state: State):
    response = llm_main.invoke(
       "Rewrite the question below as a short search query of 3-8 keywords with the same meaning. "
        "Do not add new questions or details. Return ONLY the query.\n\n"
        f"Question: {state['query']}"
    )


    new_question = response.content.strip()
    print(f"[rewrite] '{state['query']}' -> '{new_question}'")
    return {"query": new_question, "rewrites": state["rewrites"] + 1}

#generate node
def generate(state: State):
    context = "\n\n".join(doc.page_content for doc in state["docs"])
    print("Context: ",context)
    response = llm_main.invoke(
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['query']}"
    )
    print("[generate] answer produced")

    return {"messages": [AIMessage(response.content)]}
                          # nothing relevant, but we can try again


#fallback node
def fallback(state: State):
    print("[fallback] retry limit reached")
    return {"messages": [AIMessage("I'm not sure, let me hand you to a human.")]}
 


AGENT_PROMPT = SystemMessage(content=(
    "You help with order status and refunds for an online store.\n"
    "Before calling calculate_refund you need BOTH the price and the discount percent, "
    "stated explicitly by the customer. If either is missing, ask the customer for it "
    "and do not call the tool without them. Never assume or invent a value. "
    "If the customer says there is no discount, use 0."
))


def agent(state):
   return {"messages": [llm_with_tools.invoke([AGENT_PROMPT] + state["messages"])]}

def build_graph(checkpointer):
    # Graph builder
    builder = StateGraph(State)

    # Define nodes: these do the work
    builder.add_node("retrieve", retrieve)
    builder.add_node("router", router)
    builder.add_node("grade", grade)
    builder.add_node("generate", generate)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("fallback", fallback)
    builder.add_node("rewrite", rewrite)
    builder.add_node("refuse", refuse)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_after_router, ["retrieve", "agent", "refuse"])
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", route_after_grade, ["generate", "fallback", "rewrite"])
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)
    builder.add_edge("tools", "agent")

    builder.add_edge("refuse", END)

   
    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import MemorySaver
    
    graph = build_graph(MemorySaver())

    graph.get_state(cfg).next


    '''tests = ["How long does shipping take?", "Can I send stuff back?",
             "Write me a poem", "Where is order 123?"]
    for i, q in enumerate(tests):
        out = graph.invoke({"messages": [HumanMessage(q)]},
                           config={"configurable": {"thread_id": f"t{i}"}})

        print(f"{q!r} -> {out['messages'][-1].content}\n")
    
 
    tests = ["How long does shipping take?"]
    for i, q in enumerate(tests):
        out = graph.invoke({"messages": [HumanMessage(q)]},
                           config={"configurable": {"thread_id": f"t{i}"}})

        print(f"{q!r} -> {out['messages'][-1].content}\n")

    cfg = {"configurable": {"thread_id": "r1"}}
    out = graph.invoke({"messages": [HumanMessage("Refund an item priced 100 with a 20% discount, order 123")]}, config=cfg)
    print(out.get("__interrupt__"))                       # should show the approval payload
    out = graph.invoke(Command(resume="approve"), config=cfg)
    print(out["messages"][-1].content)






cfg = {"configurable": {"thread_id": "1", "recursion_limit": 10}}

#out = graph.invoke({"messages": [HumanMessage("Refund me for an item priced 100 with 20% discount, order 123")]}, config=cfg)


def ask(text, thread):
    cfg = {"configurable": {"thread_id": thread, "recursion_limit": 25}}
    out = graph.invoke({"messages": [HumanMessage(text)]}, config=cfg)
    print("INTERRUPT:", out["__interrupt__"]) if "__interrupt__" in out else print("ANSWER:", out["messages"][-1].content)
    return cfg

def resume(decision, cfg):
    out = graph.invoke(Command(resume=decision), config=cfg)
    print("ANSWER:", out["messages"][-1].content)


 

#ask("Do you sell pizza?", "b1")
#ask("What payment methods do you accept?", "b2")
#ask("Do you ship to Kazakhstan?", "b3")
#ask("", "b4")


#ask("Where is order 999?", "c1")
cfg = ask("Refund an item priced 100 with a 20% discount", "c2")
#resume("approve", cfg)
#resume("reject", cfg)
resume("maybe", cfg)
'''

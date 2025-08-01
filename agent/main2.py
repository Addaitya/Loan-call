import json
from datetime import datetime, date, timedelta
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.types import interrupt
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages.ai import AIMessage
from langchain_core.messages.human import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver


from agent.state import State
from agent.utils import get_llm, get_prompts
from agent.tools import Core_conversation
from agent.subgraphs.identity import identity_subgraph
from agent.subgraphs.core_conversation import core_conversation_subgraph

prompts = get_prompts()


def human_feedback(state: State):
    """
    Add interrupt in the graph, get human feedback, and add to the state
    """
    feedback = interrupt("Pls provide answer")
    return {"messages": [feedback]}


def route_human_feedback(state: State):
    if "curr_agent" not in state:
        raise ValueError("Curr_agent field is empty in the state.")
    return state["curr_agent"]


def summarise(state: State):
    # summarise on core_conversation_messages
    conversation = []

    for msg in state['core_conversation_messages']:
        if msg.content.strip() != "":
                conversation.append(msg.content.strip())
    prompt = """
        Summarise the previous conversation with user and re ask the last question of the conversation.
        User response
        Action: core_conversation agent
    """
    llm = get_llm()
    llm_with_tools = llm.bind_tools([Core_conversation])
    summary = llm_with_tools.invoke([{"role": "system", "content": prompt}, {"role": "human", "content": "\n".join(conversation)}])
    
    return {"messages": [summary], "curr_agent": summarise.__name__}


def route_summarise(state: State):
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == Core_conversation.__name__:
            return "core_conversation_subgraph"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback_master"

def route_identity_subgraph(state: State):
    """
    if new call directly route to conversation_subgraph
    if old call recurrented, route to summarise.
    if end user not identified end call
    """
    if not state['identity_confirmed']:
        return "end_call_master"
    elif state['should_summarise']:
        return "summarise"
    return "core_conversation_subgraph"

def end_call_master(state: State):
    return {}

# master graph
workflow = StateGraph(State)
workflow.add_edge(START, "identity_subgraph")

workflow.add_node("core_conversation_subgraph", core_conversation_subgraph)
workflow.add_node("identity_subgraph", identity_subgraph)
workflow.add_node(summarise)
workflow.add_node(end_call_master)
workflow.add_node("human_feedback_master", human_feedback)

workflow.add_conditional_edges(
    "identity_subgraph",
    route_identity_subgraph,
    path_map={
        "core_conversation_subgraph": "core_conversation_subgraph",
        "summarise":"summarise",
        "end_call_master": "end_call_master"
    }
)
workflow.add_conditional_edges(
    "summarise",
    route_summarise,
    {
        "human_feedback_master": "human_feedback_master",
        "core_conversation_subgraph":"core_conversation_subgraph"
    }
)

workflow.add_conditional_edges(
    "human_feedback_master",
    route_human_feedback,
    path_map={
        "summarise": "summarise"
    }
)

workflow.add_edge("core_conversation_subgraph", "end_call_master")
workflow.add_edge("end_call_master", END)

memory = InMemorySaver()
graph = workflow.compile(checkpointer=memory)

if __name__ == "__main__":
    # create digram for agent flow
    png_data = graph.get_graph().draw_mermaid_png()
    print("This will take some time...")
    with open("workflow2.png", "wb") as f:
        f.write(png_data)
import json
from langgraph.graph import StateGraph, START, END
from agent.state import State
from langgraph.types import interrupt
from langchain_core.messages.human import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from agent.utils import get_llm, get_prompts
from agent.tools import Reason_asker_agent, Operation_issue, End_call

prompts = get_prompts()

def loan_info_agent(state: State):
    """
    set curr_agent to load_info_agent
    Provide info about emi repayment ask for maintaining balance in account
    move to reason_asker_agent
    if operation issue route to operation_issue node
    """
    prompt_template = prompts.get("loan_info_agent", "")

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messages}")]
    )

    llm = get_llm()
    tools = [Reason_asker_agent, Operation_issue]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)

    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["core_conversation_messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    return {"messages":response, "core_conversation_messages": response, "curr_agent": loan_info_agent.__name__}

def route_loan_info_agent(state: State):
    """
    route to:
        operation_issue
        reason_asker_agent
        human_feedback
    """
    messages = state.get("core_conversation_messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == Reason_asker_agent.__name__:
            return "reason_asker_agent"
        elif tool["name"] == Operation_issue.__name__:
            return "operation_issue"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback_conversation"


def reason_asker_agent(state: State):
    """
    set curr_agent to reason_asker_agent
    Ask for reason.
    if operation issue route to operation_issue node
    add late payment reason state key
    add reason type in state key
    """
    prompt_template = prompts.get("reason_asker_agent", "")

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messages}")]
    )

    llm = get_llm()
    tools = [End_call, Operation_issue]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)

    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["core_conversation_messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    late_payment_reason = ""
    late_payment_reason_type = "other"

    # extract reason type and reason to store in state
    if (
        hasattr(response, "tool_calls")
        and len(response.tool_calls) > 0
        and response.tool_calls[0]["name"] == End_call.__name__
    ):
        # based on last two conversation fetch call_back
        messages = state["core_conversation_messages"]
        last_two = []
        cnt = 0
        for msg in messages[::-1]:
            if msg.content.strip() != "":
                last_two.append(msg.content.strip())
                cnt += 1
            if cnt >= 2:
                break

        extract_reason_prompt = prompts["extract_reason"]
        res = llm.invoke(
            [
                {"role": "system", "content": extract_reason_prompt},
                {"role": "human", "content": "\n".join(last_two)},
            ]
        )
        reason = json.loads(res.content)
        late_payment_reason_type = reason["reason_type"].lower()
        late_payment_reason = reason["reason"]

    return {
        "core_conversation_messages": [response],
        "messages": [response],
        "curr_agent": reason_asker_agent.__name__,
        "late_payment_reason_type": late_payment_reason_type,
        "late_payment_reason": late_payment_reason,
    }

def route_reason_asker_agent(state: State):
    """
    route to:
        operation_issue
        end_call
        human_feedback
    """

    messages = state.get("core_conversation_messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == End_call.__name__:
            return "end_call_core"
        elif tool["name"] == Operation_issue.__name__:
            return "operation_issue"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback_conversation"


def operation_issue(state: State):
    """
    set curr_agent to operation_issue
    enquire about the misunderstanding
    make is_operation_issue = true
    add state key operation_issue_reason
    """

    return {}


def route_operation_issue(state: State):
    """
    route_to:
        end_call
        human_feedback
    """
    return "end_call_core"

def end_call2(state: State):
    return {"core_conversation_messages": "Call ended.", "messages": "call ended"}


def human_feedback2(state: State):
    """
    Add interrupt in the graph, get human feedback, and add to the state
    """
    feedback = interrupt("Pls provide answer")
    return {"core_conversation_messages": [HumanMessage(feedback)], "messages": [HumanMessage(feedback)]}

def route_human_feedback(state: State):
    if "curr_agent" not in state:
        raise ValueError("Curr_agent field is empty in the state.")
    return state["curr_agent"]

core_conversation_subgraph_workflow = StateGraph(State)

core_conversation_subgraph_workflow.add_node(loan_info_agent)
core_conversation_subgraph_workflow.add_node(reason_asker_agent)
core_conversation_subgraph_workflow.add_node("end_call_core", end_call2)
core_conversation_subgraph_workflow.add_node(operation_issue)
core_conversation_subgraph_workflow.add_node("human_feedback_conversation", human_feedback2)

core_conversation_subgraph_workflow.add_edge(START, "loan_info_agent")
core_conversation_subgraph_workflow.add_conditional_edges(
    "loan_info_agent",
    route_loan_info_agent,
    path_map={
        "operation_issue": "operation_issue",
        "reason_asker_agent": "reason_asker_agent",
        "human_feedback_conversation": "human_feedback_conversation",
    },
)

core_conversation_subgraph_workflow.add_conditional_edges(
    "reason_asker_agent",
    route_reason_asker_agent,
    path_map={
        "operation_issue": "operation_issue",
        "end_call_core": "end_call_core",
        "human_feedback_conversation": "human_feedback_conversation",
    },
)

core_conversation_subgraph_workflow.add_conditional_edges(
    "operation_issue",
    route_operation_issue,
    path_map={
        "human_feedback_conversation": "human_feedback_conversation",
        "end_call_core": "end_call_core",
    },
)

core_conversation_subgraph_workflow.add_conditional_edges(
    "human_feedback_conversation",
    route_human_feedback,
    {
        "loan_info_agent": "loan_info_agent",
        "reason_asker_agent": "reason_asker_agent",
        "operation_issue": "operation_issue",
    },
)

core_conversation_subgraph_workflow.add_edge("end_call_core", END)

core_conversation_subgraph = core_conversation_subgraph_workflow.compile()

if __name__ == "__main__":
    # create digram for agent flow
    png_data = core_conversation_subgraph.get_graph().draw_mermaid_png()
    print("This will take some time...")
    with open("core_conversation_subgraph.png", "wb") as f:
        f.write(png_data)
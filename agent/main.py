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

from agent.utils import get_llm, get_prompts
from agent.tools import (
    Call_back_agent,
    Loan_info_agent,
    Identity_disposition_agent,
    End_call,
    Reason_asker_agent,
    Operation_issue,
)

prompts = get_prompts()


class State(TypedDict):
    curr_agent: str
    curr_datetime: datetime
    call_back_datetime: datetime
    is_operational_issue: bool
    operational_issue: str
    late_payment_reason_type: Literal[
        "financial",
        "medical",
        "job_loss",
        "salary_issue",
        "other",
    ]
    late_payment_reason: str
    user_name: str
    phone_number: str
    loan_product: str
    loan_due_date: date
    is_wrong_number: bool
    ideal_sufficient_balance: str
    messages: Annotated[list[AnyMessage], add_messages]


# node implementation
def identity_checker(state: State):
    """
    set curr_agent to identity_checker
    if wrong_no, set is_wrong_number: true and route to end_call
        Busy or not avaiable call call_back agent
        otherwise call to loan_info agent
    no interrupt required.
    """
    prompt_template = prompts.get("identity_checker", "")

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messages}")]
    )

    llm = get_llm()
    tools = [Call_back_agent, Identity_disposition_agent, Loan_info_agent, End_call]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)
    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    return {"messages": [response], "curr_agent": identity_checker.__name__}


def route_identity_checker(state: State):
    """
    route to:
        end_call(for wrong number)
        loan_info_agent
        call_back_agent
        identity_disposition
    """
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("The value of message key in state is empty.")

    last_msg = messages[-1]

    if not hasattr(last_msg, "tool_calls") or len(last_msg.tool_calls) == 0:
        print(last_msg)
        raise KeyError("There is no tool call in identity checker node.")

    tool = last_msg.tool_calls[0]
    if tool["name"] == Call_back_agent.__name__:
        return "call_back_agent"
    elif tool["name"] == Identity_disposition_agent.__name__:
        return "identity_disposition"
    elif tool["name"] == Loan_info_agent.__name__:
        return "loan_info_agent"
    elif tool["name"] == End_call.__name__:
        return "end_call"
    else:
        raise KeyError("Unknown Tool Called.")


def identity_disposition(state: State):
    """
    set curr_agent to identity_disposition
    If not speaking to cutomer x. Do you know x?
        if no end conversation add is_wrong_number: false
        if you know x move call_back agent for when x is available.
    """
    prompt_template = prompts.get("identity_disposition", "")

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messages}")]
    )

    llm = get_llm()
    tools = [Call_back_agent, Loan_info_agent, End_call]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)
    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    return {"messages": [response], "curr_agent": identity_disposition.__name__}


def route_identity_disposition(state: State):
    """
    route to:
        loan_info_agent
        call_back_agent
        human_feedback
    """
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]
        if tool["name"] == Call_back_agent.__name__:
            return "call_back_agent"
        elif tool["name"] == Loan_info_agent.__name__:
            return "loan_info_agent"
        elif tool["name"] == End_call.__name__:
            return "end_call"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback"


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


def call_back_agent(state: State):
    """
    set curr_agent to call_back_agent
    ask for when to call
    set call_back datetime
    route to end node
    """
    prompt_template = prompts.get("call_back_agent", "")

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messages}")]
    )

    llm = get_llm()
    tools = [End_call]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)

    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    call_back_datetime = datetime.now() + timedelta(minutes=10)

    # extract resheduled datetime and store in state
    if hasattr(response, "tool_calls") and len(response.tool_calls) > 0:
        # based on last two conversation fetch call_back
        messages = state["messages"]
        last_two = []
        cnt = 0
        for msg in messages[::-1]:
            if msg.content.strip() != "":
                last_two.append(msg.content.strip())
                cnt += 1
            if cnt == 2:
                break

        extract_datetime_prompt = prompts["extract_datetime"].format(
            curr_datetime=datetime.now()
        )
        res = llm.invoke(
            [
                {"role": "system", "content": extract_datetime_prompt},
                {"role": "human", "content": "\n".join(last_two)},
            ]
        )

        try:
            if res.content:
                call_back_datetime = datetime.strptime(res.content, "%Y-%m-%d %H:%M:%S")
        except Exception as e:
            print(f"Error in setting call_back_datetime, {e}")

    return {
        "messages": [response],
        "curr_agent": call_back_agent.__name__,
        "call_back_datetime": call_back_datetime,
    }


def route_call_back_agent(state: State):
    """
    route to:
        human_feedback
        end_call
    """
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == End_call.__name__:
            return "end_call"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback"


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
    tools = [Reason_asker_agent, Call_back_agent, Operation_issue]

    llm_with_tools = llm.bind_tools(tools)

    runnable = prompt | llm_with_tools

    response = runnable.invoke(state)

    while not response.content and (
        not hasattr(response, "tool_calls") or len(response.tool_calls) == 0
    ):
        state["messages"] += [HumanMessage("Give real response.")]
        response = runnable.invoke(state)

    return {"messages": response, "curr_agent": loan_info_agent.__name__}


def route_loan_info_agent(state: State):
    """
    route to:
        operation_issue
        reason_asker_agent
        human_feedback
    """
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == Call_back_agent.__name__:
            return "call_back_agent"
        elif tool["name"] == Reason_asker_agent.__name__:
            return "reason_asker_agent"
        elif tool["name"] == Operation_issue.__name__:
            return "operation_issue"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback"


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
        state["messages"] += [HumanMessage("Give real response.")]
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
        messages = state["messages"]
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

    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == End_call.__name__:
            return "end_call"
        elif tool["name"] == Operation_issue.__name__:
            return "operation_issue"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback"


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
    return "end_call"


def end_call(state: State):
    """
    includes processing required to end call
    store the state to db
    """
    pass


workflow = StateGraph(State)
workflow.add_node(identity_checker)
workflow.add_node(call_back_agent)
workflow.add_node(loan_info_agent)
workflow.add_node(identity_disposition)
workflow.add_node(human_feedback)
workflow.add_node(reason_asker_agent)
workflow.add_node(operation_issue)
workflow.add_node(end_call)


# node connections
workflow.add_edge(START, "identity_checker")
workflow.add_conditional_edges(
    "identity_checker",
    route_identity_checker,
    path_map={
        "call_back_agent": "call_back_agent",
        "loan_info_agent": "loan_info_agent",
        "end_call": "end_call",
        "identity_disposition": "identity_disposition",
        # "human_feedback": "human_feedback",
    },
)
workflow.add_conditional_edges(
    "identity_disposition",
    route_identity_disposition,
    path_map={
        "call_back_agent": "call_back_agent",
        "loan_info_agent": "loan_info_agent",
        "end_call": "end_call",
        "human_feedback": "human_feedback",
    },
)

workflow.add_conditional_edges(
    "call_back_agent",
    route_call_back_agent,
    path_map={"end_call": "end_call", "human_feedback": "human_feedback"},
)
workflow.add_conditional_edges(
    "loan_info_agent",
    route_loan_info_agent,
    path_map={
        "operation_issue": "operation_issue",
        "reason_asker_agent": "reason_asker_agent",
        "call_back_agent": "call_back_agent",
        "human_feedback": "human_feedback",
    },
)

workflow.add_conditional_edges(
    "reason_asker_agent",
    route_reason_asker_agent,
    path_map={
        "operation_issue": "operation_issue",
        "end_call": "end_call",
        "human_feedback": "human_feedback",
    },
)

workflow.add_conditional_edges(
    "operation_issue",
    route_operation_issue,
    path_map={
        "human_feedback": "human_feedback",
        "end_call": "end_call",
    },
)

workflow.add_conditional_edges(
    "human_feedback",
    route_human_feedback,
    {
        # "identity_checker":"identity_checker",
        "identity_disposition": "identity_disposition",
        "loan_info_agent": "loan_info_agent",
        "reason_asker_agent": "reason_asker_agent",
        "operation_issue": "operation_issue",
        "call_back_agent": "call_back_agent",
    },
)
workflow.add_edge("end_call", END)


checkpointer = InMemorySaver()
graph = workflow.compile(checkpointer=checkpointer)
# checkpointer for short-term memory
# store for long-term memory

if __name__ == "__main__":
    # create digram for agent flow
    png_data = graph.get_graph().draw_mermaid_png()
    print("This will take some time...")
    with open("workflow.png", "wb") as f:
        f.write(png_data)

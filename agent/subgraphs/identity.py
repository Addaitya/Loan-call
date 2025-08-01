from langgraph.types import interrupt
from langgraph.graph import StateGraph, START, END
from langchain_core.messages.human import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from agent.state import State
from agent.utils import get_llm
from agent.tools import End_call


def identity_checker(state: State):
    """
    make curr_agent: identity_checker
    need further enquiry: human_feedback
    Either user idenfitied make user_identified: true
    If user not identified make user_identifield: false
    """
    prompt_template = """
    You are a Binod from aditya inc. company. You have made a phone call. You made this call regarding repayment of emi of {loan_product}.
    Your task is to identify/confirm if you are talking to {user_name} or not. 
    If user is identified or it is wrong number, end the call.
    """ 

    prompt = ChatPromptTemplate(
        messages=[("system", prompt_template), ("placeholder", "{messagse}")]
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
    
    # extract if identity confirmed or not and store in state
    identity_confirmed = False
    if hasattr(response, "tool_calls") and len(response.tool_calls) > 0:
        # based on last two conversation fetch call_back
        messages = state["messages"]
        chats = []
        for msg in messages:
            if msg.content.strip() != "":
                chats.append(msg.content.strip())


        extract_datetime_prompt = f"""
        Based on the coversation given to you. 
        Your task is to return true if {state['user_name']} is talking else return false.
        Note:
            - Do not return anything else.
        """
        res = llm.invoke(
            [
                {"role": "system", "content": extract_datetime_prompt},
                {"role": "human", "content": "\n".join(chats)},
            ]
        )

        identity_confirmed = res.content.lower() == "true"


    return {"messages": response, "curr_agent": identity_checker.__name__, "identity_confirmed": identity_confirmed}


def route_identity_checker(state: State):
    """
    by default route to human_feedback
    if tool_call route to end
    """
    messages = state.get("messages", "")
    if messages == "" or len(messages) == 0:
        raise ValueError("messages key is empty in state")

    last_msg = messages[-1]
    if hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0:
        tool = last_msg.tool_calls[0]

        if tool["name"] == End_call.__name__:
            return "end_call_identity"
        else:
            raise KeyError("Unknown Tool Called.")
    else:
        return "human_feedback_identity"

def human_feedback1(state: State):
    """
    Add interrupt in the graph, get human feedback, and add to the state
    """
    feedback = interrupt("Pls provide answer")
    return {"messages": [HumanMessage(feedback)]}


def route_human_feedback1(state: State):
    if "curr_agent" not in state:
        raise ValueError("Curr_agent field is empty in the state.")
    return state["curr_agent"]

def end_call1(state: State):
    return {"messages": []}

identity_subgraph_workflow = StateGraph(State)

identity_subgraph_workflow.add_node(identity_checker)
identity_subgraph_workflow.add_node("end_call_identity", end_call1)
identity_subgraph_workflow.add_node("human_feedback_identity", human_feedback1)

identity_subgraph_workflow.add_edge(START, "identity_checker")
identity_subgraph_workflow.add_conditional_edges(
    "identity_checker",
    route_identity_checker,
    path_map={
        "human_feedback_identity":"human_feedback_identity",
        "end_call_identity": "end_call_identity"
    }
)

identity_subgraph_workflow.add_conditional_edges(
    "human_feedback_identity",
    route_human_feedback1,
    {
        "identity_checker":"identity_checker"
    },
)
identity_subgraph_workflow.add_edge("end_call_identity", END)
identity_subgraph = identity_subgraph_workflow.compile()

if __name__ == "__main__":
    # create digram for agent flow
    png_data = identity_subgraph.get_graph().draw_mermaid_png()
    print("This will take some time...")
    with open("identity_subgraph.png", "wb") as f:
        f.write(png_data)
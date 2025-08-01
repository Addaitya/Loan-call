from datetime import datetime, date
from typing import TypedDict, Literal, Annotated
from langgraph.graph.message import AnyMessage, add_messages


class State(TypedDict):
    is_end_call: bool
    should_summarise: bool
    identity_confirmed: bool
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
    core_conversation_messages: Annotated[list[AnyMessage], add_messages]
    messages: Annotated[list[AnyMessage], add_messages]
    
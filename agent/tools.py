from pydantic import BaseModel

class Loan_info_agent(BaseModel):
    """
    Loan_info_agent agent  will have main conversation related loan/emi. 
    Call this agent if you are talking to right person.
    """

class Call_back_agent(BaseModel):
    """
    Call_back_agent agent handles reschduleing the call. 
    Call this agent if the person is busy or can't talk right now.
    """

class Identity_disposition_agent(BaseModel):
    """
    Identity_disposition agent handles call the person on the call is not the intended customer.
    Call this agent when you are to someone else on conversation.
    """

class End_call(BaseModel):
    """
    End_call agent handles ending the call conversation.
    Call this agent when the conversation have ended.
    """

class Reason_asker_agent(BaseModel):
    """
    Reason_asker_agent ask user why they have insufficient balance.
    Call this agent when you have to ask reason of insufficient balance.
    """

class Operation_issue(BaseModel):
    """
    The OperationIssue agent handles any misunderstandings encountered by the user.
    Invoke this agent when there is a sufficient balance or an EMI-related confusion.
    """

class Core_conversation(BaseModel):
    """
    Core_conversation agent have main conversation that we want to have end user.
    Call this to move conversation forward. 
    """

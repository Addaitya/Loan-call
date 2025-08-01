import os
import yaml
from functools import cache
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

PROMPT_CONFIG = "agent/prompts.yaml"
LLM_MODEL_NAME= os.getenv("LLM_MODEL_NAME")
LLM_API_KEY= os.getenv("LLM_API_KEY")

def get_llm()-> ChatGroq:
    """
    Returns ChatLLM object.
    """
    llm = ChatGroq(model=LLM_MODEL_NAME, api_key=LLM_API_KEY)
    return llm

@cache
def get_prompts()->dict:
    """
    Returns dictionary of prompts for ai assistant.
    """
    with open(PROMPT_CONFIG, "r") as f:
        prompts = yaml.safe_load(f)
    return prompts

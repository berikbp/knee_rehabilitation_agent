from langchain_openai import ChatOpenAI

from agents.config import LLM_MODEL, LLM_TEMPERATURE

_llm = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    return _llm

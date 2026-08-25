"""Helpers shared by agent nodes."""

from langchain_core.messages import AIMessage

from agents.tools import _cache


def extract_tool_calls(agent_name: str, messages) -> list:
    calls = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            for tc in message.tool_calls:
                calls.append(
                    {
                        "agent": agent_name,
                        "tool": tc["name"],
                        "args": {
                            k: v
                            for k, v in tc["args"].items()
                            if isinstance(v, (str, int, float, bool))
                        },
                    }
                )
    return calls


def require_cache(session_id: str, key: str):
    value = _cache.get(session_id, key)
    if value is None:
        raise RuntimeError(
            f"Missing '{key}' for session {session_id}; an upstream step did not run."
        )
    return value

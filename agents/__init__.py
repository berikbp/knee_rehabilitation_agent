"""Tool-grounded multi-agent knee rehabilitation assistant built on LangGraph."""

from agents import _bootstrap
from agents._bootstrap import ensure_runtime_compat

ensure_runtime_compat()

from agents.graph import build_graph

__all__ = ["build_graph"]

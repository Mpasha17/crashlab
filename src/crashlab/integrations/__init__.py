"""Integrations with LLM libraries and protocols that are not plain clients.

``crashlab.instrument()`` / ``uninstrument()`` / ``instrumented()`` auto-patch
provider SDKs (OpenAI, Anthropic, LiteLLM, Google GenAI) so frameworks that
construct a client internally are recorded without a private ``_client`` hook.

``crashlab.integrations.litellm`` (``patch`` / ``unpatch``), ``.mcp``
(``wrap_mcp_session``), ``.langchain`` (``CrashlabCallbackHandler``) and
``.frameworks`` (OpenAI Agents SDK, PydanticAI, CrewAI) and ``.frameworks_extra``
(LlamaIndex, smolagents, Haystack) and ``.openai_agents``
(``wrap_openai_agent``, ``wrap_openai_runner``, ``instrument_openai_agents``). Optional packages are
imported only when the corresponding integration is used — and the frameworks
adapters never import ``agents``, ``pydantic_ai``, ``crewai``, ``llama_index``,
``smolagents`` or ``haystack`` at all — so a
missing optional package never breaks ``import crashlab``.
"""

from __future__ import annotations

from typing import Any

from .frameworks import (
    CrewAICallback,
    OpenAIAgentsTracingProcessor,
    PydanticAIAdapter,
    crashlab_tracing_processor,
    wrap_crew,
    wrap_pydantic_ai_agent,
)
from .frameworks_extra import (
    HaystackTracer,
    LlamaIndexHandler,
    crashlab_step_callback,
    llama_index_handler,
    wrap_pipeline,
    wrap_query_engine,
    wrap_smolagent,
)
from .instrument import instrument, instrumented, uninstrument
from .openai_agents import (
    OpenAIAgentsAdapter,
    instrument_openai_agents,
    openai_agents_processor,
    wrap_openai_agent,
    wrap_openai_runner,
)

__all__ = [
    "CrashlabCallbackHandler",
    "CrewAICallback",
    "HaystackTracer",
    "LlamaIndexHandler",
    "OpenAIAgentsAdapter",
    "OpenAIAgentsTracingProcessor",
    "PydanticAIAdapter",
    "crashlab_callback",
    "crashlab_step_callback",
    "crashlab_tracing_processor",
    "frameworks",
    "frameworks_extra",
    "instrument",
    "instrument_langchain",
    "instrument_openai_agents",
    "instrumented",
    "langchain",
    "litellm",
    "llama_index_handler",
    "mcp",
    "openai_agents",
    "openai_agents_processor",
    "uninstrument",
    "wrap_crew",
    "wrap_mcp_session",
    "wrap_pipeline",
    "wrap_pydantic_ai_agent",
    "wrap_query_engine",
    "wrap_langchain",
    "wrap_langgraph",
    "wrap_openai_agent",
    "wrap_openai_runner",
    "wrap_smolagent",
]


def __getattr__(name: str) -> Any:
    # Submodules (litellm, mcp, langchain, frameworks) are loaded by the import
    # system, not here: `from . import litellm` inside __getattr__ recurses.
    if name == "wrap_mcp_session":
        from crashlab.integrations.mcp import wrap_mcp_session as fn

        globals()[name] = fn
        return fn
    if name == "CrashlabCallbackHandler":
        from crashlab.integrations.langchain import CrashlabCallbackHandler as cls

        globals()[name] = cls
        return cls
    if name in {
        "crashlab_callback",
        "wrap_langgraph",
        "wrap_langchain",
        "instrument_langchain",
        "uninstrument_langchain",
    }:
        from crashlab.integrations import langchain

        value = getattr(langchain, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

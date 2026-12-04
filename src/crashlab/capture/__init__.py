"""Capture layer: client proxies, tool and agent decorators."""

from __future__ import annotations

from typing import Any

from .agent import agent, child_env, record
from .tools import clear_fakes, fake_tool, tool


def _module_root(obj: Any) -> str:
    return (type(obj).__module__ or "").split(".")[0]


def wrap(client: Any, *, provider: str | None = None, agent: str | None = None) -> Any:
    """Return a recording proxy for an LLM client.

    - ``openai.OpenAI`` / ``AsyncOpenAI`` and any OpenAI-compatible client (Ollama, vLLM,
      LiteLLM proxy, OpenRouter ...): ``chat.completions.create`` and ``responses.create``.
    - ``anthropic.Anthropic`` / ``AsyncAnthropic``: ``messages.create`` and
      ``messages.stream``.
    - ``google.genai.Client`` (the ``google-genai`` SDK, not required):
      ``models.generate_content`` / ``generate_content_stream`` and ``chats.create``
      (``send_message`` / ``send_message_stream``), plus the async API on ``client.aio``.
    - ``httpx.Client`` / ``httpx.AsyncClient`` (raw HTTP calls to OpenAI-compatible, Anthropic
      or Gemini REST endpoints): same as :func:`crashlab.wrap_httpx`.
    - the ``litellm`` module: same as ``crashlab.integrations.litellm.patch()``.

    ``provider`` forces the adapter (``"openai"``, ``"anthropic"``, ``"litellm"``,
    ``"google_genai"``); other values are treated as OpenAI-compatible and used as
    ``gen_ai.provider.name``.

    ``agent`` names the agent that owns this client in a multi-agent app (one client per
    agent, as OpenAI Agents SDK, AutoGen, CrewAI and PydanticAI agents allow): every
    call it makes is recorded with ``gen_ai.agent.name``, and tool steps requested by
    those calls inherit it. For one client shared by several agents use
    :func:`crashlab.agent_scope`. Labels only: replay and request hashes are unchanged.
    """
    if agent is not None and (not isinstance(agent, str) or not agent.strip()):
        raise ValueError("crashlab.wrap(): agent= must be a non-empty string")
    if _module_root(client) == "httpx" or type(client).__module__.startswith("httpx"):
        from .httpx_client import is_httpx_client, wrap_httpx

        if is_httpx_client(client):
            return wrap_httpx(client, agent=agent)
    if getattr(client, "__crashlab_wrapped__", False):
        if agent is not None and getattr(client, "_crashlab_agent", None) != agent:
            # re-label: wrap the original client again under the new name
            return wrap(client.unwrapped, provider=provider, agent=agent)
        return client
    root = provider or _module_root(client)
    if root == "litellm" or getattr(client, "__name__", None) == "litellm":
        from .litellm import patch

        if agent is not None:
            raise TypeError(
                "crashlab.wrap(litellm, agent=...): litellm is patched module-wide, so its "
                "calls cannot be named per client; use `with crashlab.agent_scope(name):`"
            )
        patch(client if getattr(client, "__name__", None) == "litellm" else None)
        return client

    from .anthropic import looks_like_anthropic, wrap_anthropic
    from .genai import looks_like_genai, wrap_genai
    from .openai import looks_like_openai, wrap_openai

    if root in ("google_genai", "genai") or (
        looks_like_genai(client)
        and (root == "google" or (provider is None and not looks_like_openai(client)))
    ):
        return wrap_genai(client, agent=agent)
    if root == "anthropic" or (provider is None and not looks_like_openai(client)
                               and looks_like_anthropic(client)):  # fmt: skip
        return wrap_anthropic(client, agent=agent)
    if root == "openai" or provider is not None or looks_like_openai(client):
        return wrap_openai(client, provider=provider or "openai", agent=agent)
    raise TypeError(
        f"crashlab.wrap(): don't know how to wrap {type(client).__module__}."
        f"{type(client).__qualname__}. Supported: OpenAI-compatible clients "
        "(chat.completions.create or responses.create), Anthropic clients "
        "(messages.create), google.genai.Client (models.generate_content), "
        "the litellm module."
    )


def wrap_httpx(client: Any, *, agent: str | None = None) -> Any:
    """Record LLM calls made through a raw ``httpx`` client (in place)."""
    from .httpx_client import wrap_httpx as _wrap

    return _wrap(client, agent=agent)


__all__ = ["agent", "child_env", "clear_fakes", "fake_tool", "record", "tool", "wrap", "wrap_httpx"]

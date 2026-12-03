"""Small runtime contract around the existing HealthRAG chat paths.

The Streamlit demo can supply a provider choice, conversation history, local
database path, and synthetic patient focus. It does not authenticate a person
or tenant and does not attach user authorization scopes to a request. The
service's local synthetic-data policy is not a production identity. Actor,
tenant, consent, and caller-scope fields are therefore deferred until a trusted
authentication adapter exists; they must never be inferred from model output.

Provider API keys are passed as separate, short-lived per-call arguments only
when invoking a provider. They are not fields on ``RequestContext`` or stored
on shared/session runtime instances.
"""
from __future__ import annotations

import asyncio
import contextvars
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

if __package__:
    from .agent_adapter import ServiceAgentTools, _run_mcp_agent
    from .healthrag import run_agent
    from .service import HealthRAGService
else:  # pragma: no cover - supports direct module imports from package folder
    from agent_adapter import ServiceAgentTools, _run_mcp_agent
    from healthrag import run_agent
    from service import HealthRAGService


AgentMode = Literal["offline", "openai", "gemini"]
AGENT_RUNTIME_ENV = "HEALTHRAG_AGENT_RUNTIME"
AGENT_RUNTIME_NAMES = frozenset({"legacy", "agno"})


@dataclass(frozen=True)
class RequestContext:
    """Trusted conversational context supplied separately from model arguments.

    ``patient_id`` is the app's current synthetic chart focus, not an
    authenticated authorization grant. ``history`` is the transcript assembled
    by the app. This Streamlit demo has no authenticated actor, tenant, or
    request-scoped user permissions, so those identity/scope fields are
    deliberately absent and deferred to a trusted auth adapter.
    """

    patient_id: str | None = None
    history: Sequence[Mapping[str, str]] = field(default_factory=tuple, repr=False, compare=False)

    def __post_init__(self):
        # Copy each mapping so later Streamlit state mutation cannot alter an
        # already-built request context.
        object.__setattr__(self, "history", tuple(dict(item) for item in self.history))


@dataclass(frozen=True)
class RuntimeOptions:
    """Non-identity settings needed to preserve the current legacy call paths."""

    mode: AgentMode
    interface: str = "streamlit-assistant"
    tool_names: tuple[str, ...] = ()
    service: HealthRAGService | None = field(default=None, repr=False, compare=False)
    database_path: str | Path | None = None
    data_backend: str | None = None
    system_prompt: str | None = field(default=None, repr=False, compare=False)
    model: str | None = None

    def __post_init__(self):
        if self.mode not in {"offline", "openai", "gemini"}:
            raise ValueError("Runtime mode must be 'offline', 'openai', or 'gemini'.")
        object.__setattr__(self, "tool_names", tuple(self.tool_names))


@dataclass(frozen=True)
class AgentAnswer:
    """Current UI-compatible answer plus provider trace metadata.

    Evidence references remain represented by the existing ``trace`` payload.
    Structured findings, warnings, and a runtime trace ID are not synthesized
    until those contracts are available from the current app paths.
    """

    answer: str
    trace: Sequence[dict[str, Any]] = field(default_factory=tuple)
    mode: str | None = None
    provider: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_response(cls, response: Mapping[str, Any]) -> "AgentAnswer":
        known = {"answer", "trace", "mode", "provider"}
        return cls(
            answer=str(response.get("answer", "No response was returned.")),
            trace=tuple(response.get("trace") or ()),
            mode=response.get("mode"),
            provider=response.get("provider"),
            extra={key: value for key, value in response.items() if key not in known},
        )

    def to_response(self) -> dict[str, Any]:
        """Return the dictionary shape expected by the existing Streamlit UI."""
        response: dict[str, Any] = {"answer": self.answer, "trace": list(self.trace)}
        if self.mode is not None:
            response["mode"] = self.mode
        if self.provider is not None:
            response["provider"] = self.provider
        response.update(self.extra)
        return response


class AgentRuntime(Protocol):
    """Runtime interface shared by provider and deterministic chat execution."""

    async def run(self, question: str, context: RequestContext, options: RuntimeOptions,
                  *, api_key: str | None = None) -> AgentAnswer:
        """Answer a user turn using only application-provided trusted context."""


class LegacyRuntime:
    """Delegate to the current deterministic or provider-backed implementation."""

    async def run(self, question: str, context: RequestContext, options: RuntimeOptions,
                  *, api_key: str | None = None) -> AgentAnswer:
        if options.mode == "offline":
            if options.service is None:
                raise ValueError("Offline chat requires the application HealthRAG service.")
            tools = ServiceAgentTools(
                options.service,
                context.patient_id,
                options.interface,
                tool_names=options.tool_names or None,
            )
            response = run_agent(question, tools, mode="offline")
            response.setdefault("provider", "offline")
            return AgentAnswer.from_response(response)

        backend_options = {"data_backend": options.data_backend} if options.data_backend is not None else {}
        response = await _run_mcp_agent(
            question=question,
            provider=options.mode,
            api_key=api_key,
            model=options.model,
            system_prompt=options.system_prompt,
            history=[dict(item) for item in context.history],
            database_path=options.database_path,
            patient_id=context.patient_id,
            **backend_options,
        )
        return AgentAnswer.from_response(response)


def run_agent_runtime_sync(runtime: AgentRuntime, question: str, context: RequestContext,
                           options: RuntimeOptions, *, api_key: str | None = None) -> AgentAnswer:
    """Bridge Streamlit's synchronous script to the async runtime contract.

    The app normally has no running event loop, so this uses ``asyncio.run``.
    If called from a thread that already has a running loop, run the coroutine
    on a short-lived worker thread instead of attempting a nested event loop.
    """
    coroutine = runtime.run(question, context, options, api_key=api_key)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)

    copied_context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="healthrag-agent") as executor:
        future = executor.submit(copied_context.run, asyncio.run, coroutine)
        return future.result()


def configured_agent_runtime_name(value: str | None = None) -> str:
    """Read and validate ``HEALTHRAG_AGENT_RUNTIME`` without selecting a fallback."""
    configured = os.getenv(AGENT_RUNTIME_ENV, "legacy") if value is None else value
    name = configured.strip().lower() if isinstance(configured, str) else ""
    if not name:
        name = "legacy"
    if name not in AGENT_RUNTIME_NAMES:
        allowed = "|".join(sorted(AGENT_RUNTIME_NAMES))
        raise ValueError(f"{AGENT_RUNTIME_ENV} must be one of: {allowed}.")
    return name


def create_agent_runtime(value: str | None = None) -> AgentRuntime:
    """Construct the configured runtime, importing optional frameworks lazily."""
    name = configured_agent_runtime_name(value)
    if name == "legacy":
        return LegacyRuntime()
    if __package__:
        from .agno_runtime import AgnoRuntime
    else:  # pragma: no cover - supports direct module imports from package folder
        from agno_runtime import AgnoRuntime
    return AgnoRuntime()

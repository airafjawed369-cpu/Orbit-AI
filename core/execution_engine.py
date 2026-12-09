"""Google ADK execution engine wrapping Runner, sessions, and tool-call recording."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, TypeVar
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

from utils.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)


class MissingApiKeyError(RuntimeError):
    """Raised when GOOGLE_API_KEY is not configured in the environment."""


class AgentExecutionError(RuntimeError):
    """Raised when an ADK agent fails to produce a valid response."""


@dataclass
class AgentRunResult:
    """Normalized outcome returned by an ADK Runner invocation."""

    raw_text: str
    parsed: Any = None
    session_id: str = ""
    events_count: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _extract_text_from_event(event: Any) -> str:
    """Collect text parts from an ADK Event content payload."""
    content = getattr(event, "content", None)
    if content is None:
        return ""
    parts = getattr(content, "parts", None) or []
    chunks = [part.text for part in parts if getattr(part, "text", None)]
    return "\n".join(chunks).strip()


def _record_tool_events(
    event: Any,
    pending_calls: dict[str, dict[str, Any]],
    recorded: list[dict[str, Any]],
) -> None:
    """Capture function_call and function_response events yielded by ADK Runner."""
    content = getattr(event, "content", None)
    if content is None:
        return
    for part in getattr(content, "parts", None) or []:
        fc = getattr(part, "function_call", None)
        if fc is not None:
            call_id = getattr(fc, "id", None) or f"call_{len(pending_calls)}_{getattr(fc, 'name', 'tool')}"
            pending_calls[call_id] = {
                "tool_name": str(getattr(fc, "name", "unknown")),
                "arguments": dict(getattr(fc, "args", None) or {}),
            }

        fr = getattr(part, "function_response", None)
        if fr is not None:
            resp_id = getattr(fr, "id", None)
            resp_name = str(getattr(fr, "name", "unknown"))
            raw_resp = getattr(fr, "response", None)
            resp_dict = dict(raw_resp) if isinstance(raw_resp, dict) else {"output": raw_resp}

            matched = pending_calls.pop(resp_id, None) if resp_id else None
            if matched is None:
                for key, item in list(pending_calls.items()):
                    if item["tool_name"] == resp_name:
                        matched = pending_calls.pop(key)
                        break

            status = str(resp_dict.get("status", "ok"))
            recorded.append(
                {
                    "tool_name": matched["tool_name"] if matched else resp_name,
                    "arguments": matched["arguments"] if matched else {},
                    "status": "error" if status == "error" else "ok",
                    "result": resp_dict,
                    "error": resp_dict.get("error") if status == "error" else None,
                }
            )


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` wrappers if a model includes them."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


_RETRY_DELAY_RE = re.compile(
    r"(?:retry in|retryDelay['\"]?\s*[:=]\s*['\"]?)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "HIGH DEMAND", "OVERLOADED")
    )


def _compute_backoff_seconds(exc: Exception, attempt: int) -> float:
    """Respect Gemini 429 retryDelay hints (capped at 65s) or use exponential backoff."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        try:
            hinted = float(match.group(1))
            return min(max(hinted + 1.5, 5.0), 65.0)
        except ValueError:
            pass
    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc).upper():
        return min(20.0 * (attempt + 1), 65.0)
    return 2.0 * (attempt + 1)


def run_adk_agent(
    agent: LlmAgent,
    prompt: str,
    *,
    app_name: str = "orbit_ai",
    user_id: str = "orbit_user",
    session_id: str | None = None,
    output_model: type[TModel] | None = None,
    settings: Settings | None = None,
    runner_factory: Any = Runner,
    transient_retries: int = 2,
) -> AgentRunResult:
    """Execute a Google ADK LlmAgent synchronously and optionally validate output."""
    cfg = settings or get_settings()
    if not cfg.google_api_key:
        raise MissingApiKeyError(
            "GOOGLE_API_KEY is not set. Add it to your .env file or environment variables."
        )

    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt)],
    )

    last_exc: Exception | None = None
    for attempt in range(transient_retries + 1):
        session_service = InMemorySessionService()
        active_session_id = session_id or f"session_{uuid4().hex[:10]}"
        runner = runner_factory(
            app_name=app_name,
            agent=agent,
            session_service=session_service,
            auto_create_session=True,
        )

        final_text = ""
        last_text = ""
        events_count = 0
        pending_calls: dict[str, dict[str, Any]] = {}
        tool_calls: list[dict[str, Any]] = []

        try:
            for event in runner.run(
                user_id=user_id,
                session_id=active_session_id,
                new_message=message,
            ):
                events_count += 1
                _record_tool_events(event, pending_calls, tool_calls)
                text = _extract_text_from_event(event)
                if text:
                    last_text = text
                if hasattr(event, "is_final_response") and event.is_final_response() and text:
                    final_text = text
            last_exc = None
            break
        except MissingApiKeyError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < transient_retries and _is_transient_api_error(exc):
                time.sleep(_compute_backoff_seconds(exc, attempt))
                continue
            raise AgentExecutionError(
                f"ADK agent '{agent.name}' execution failed: {exc}"
            ) from exc

    if last_exc is not None:
        raise AgentExecutionError(
            f"ADK agent '{agent.name}' execution failed: {last_exc}"
        ) from last_exc

    raw_output = final_text or last_text
    if not raw_output:
        raise AgentExecutionError(
            f"ADK agent '{agent.name}' returned an empty response."
        )

    parsed_output: Any = None
    if output_model is not None:
        cleaned = _strip_markdown_fences(raw_output)
        try:
            parsed_output = output_model.model_validate_json(cleaned)
        except Exception as exc:
            raise AgentExecutionError(
                f"ADK agent '{agent.name}' produced invalid {output_model.__name__} JSON: {exc}"
            ) from exc

    return AgentRunResult(
        raw_text=raw_output,
        parsed=parsed_output,
        session_id=active_session_id,
        events_count=events_count,
        tool_calls=tool_calls,
    )

"""Sentry Agent Tracing setup and the hand-made spans the harness needs.

Model requests are traced by Sentry's Google Gen AI integration (one
`gen_ai.chat` span per generate_content call, with token usage). This module
adds what the integration cannot know about: the agent run around those calls
(`gen_ai.invoke_agent`) and each tool execution (`gen_ai.execute_tool`).
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator

import sentry_sdk
import sentry_sdk.ai
from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration

from . import __version__

AGENT_NAME = "odds-desk"
PROVIDER = "gcp.gemini"

_span_log_lock = threading.Lock()


def _make_before_send_span(span_log: str | None):
    def before_send_span(span: dict, hint: Any) -> dict:
        attributes = span.setdefault("attributes", {})
        # The integration's chat spans do not know which agent they belong to.
        if str(attributes.get("sentry.op", "")).startswith("gen_ai.") and "gen_ai.agent.name" not in attributes:
            attributes["gen_ai.agent.name"] = AGENT_NAME
        attributes.pop("process.command_args", None)
        if span_log:
            with _span_log_lock, open(span_log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(span, default=str) + "\n")
        return span

    return before_send_span


def init(span_log: str | None = None) -> bool:
    """Start Sentry. Returns True when a DSN is configured.

    `span_log` (or ODDS_SPAN_LOG) also appends every finished span to a local
    JSONL file, the same data that is sent to Sentry, for `oddsdesk report`.
    """
    dsn = os.environ.get("SENTRY_DSN") or None
    span_log = span_log or os.environ.get("ODDS_SPAN_LOG") or None
    sentry_sdk.init(
        dsn=dsn,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "development"),
        release=f"odds-desk@{__version__}",
        server_name="odds-desk",
        traces_sample_rate=1.0,
        # Prompts, tool definitions and model output are recorded on the spans.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[GoogleGenAIIntegration()],
        before_send_span=_make_before_send_span(span_log),
    )
    return dsn is not None


def flush() -> None:
    sentry_sdk.flush(timeout=10)


def set_conversation(conversation_id: str) -> None:
    """Group every turn about one question into one Sentry Conversation."""
    sentry_sdk.ai.set_conversation_id(conversation_id)


@contextmanager
def agent_span(model: str, harness: str, user_text: str) -> Iterator[Any]:
    sentry_sdk.new_trace()
    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.provider.name": PROVIDER,
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": model,
            "gen_ai.input.messages": json.dumps(
                [{"role": "user", "parts": [{"type": "text", "content": user_text}]}]
            ),
            "oddsdesk.harness": harness,
        },
    ) as span:
        yield span


@contextmanager
def tool_span(name: str, description: str, arguments: dict, harness: str) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.provider.name": PROVIDER,
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
            "oddsdesk.harness": harness,
        },
    ) as span:
        yield span


@contextmanager
def wait_span(reason: str, seconds: float) -> Iterator[Any]:
    """Time spent sleeping before a retry, so it is not an unexplained gap."""
    with sentry_sdk.start_span(
        name=f"backoff {reason}",
        attributes={"sentry.op": "oddsdesk.backoff", "oddsdesk.backoff.reason": reason, "oddsdesk.backoff.seconds": seconds},
    ) as span:
        yield span

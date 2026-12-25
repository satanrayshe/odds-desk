"""The agent loop: ask the model, run the tools it asks for, repeat.

The loop is written by hand on the google-genai SDK with automatic function
calling switched off, so that every model request and every tool execution is
its own step (and its own span) instead of one opaque call.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Callable

from google.genai import errors, types

from . import tools, tracing

DEFAULT_MODEL = "gemini-3.1-flash-lite"

SYSTEM_PROMPT = """You are a careful forecaster. You are given a yes/no question about a future event.
Research it with the tools, then give a calibrated probability that the answer is YES.

Tools:
- search_news: recent headlines for a query. Headlines are dated; prefer recent ones.
- search_markets: open prediction markets on similar questions. A market may be about a
  slightly different question or date, so treat its price as weak evidence.
- read_page: read the text of a web page when a headline is not enough. It needs a url
  from a search result; results without a url cannot be opened.
- submit_forecast: record your final answer. Always finish by calling it exactly once.

Method: start from the base rate and the status quo, then adjust for the evidence you found.
Do not say 0% or 100%. Today is {today}."""

BUDGET_PROMPT = """

You may make at most {budget} research tool calls. Every tool result tells you how many are
left. If two searches have not found a fact, rewording the search will not find it either:
read a page from the results, or forecast with what you have."""

TOOL_DECLARATIONS = [
    {
        "name": "search_news",
        "description": "Search recent news headlines. Returns title, source, date and url for each.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING", "description": "Short keyword query."}},
            "required": ["query"],
        },
    },
    {
        "name": "search_markets",
        "description": "Search open prediction markets (Manifold). Returns question, probability, traders, close date.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING", "description": "Short keyword query."}},
            "required": ["query"],
        },
    },
    {
        "name": "read_page",
        "description": "Fetch a web page and return its readable text.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"url": {"type": "STRING", "description": "Absolute http(s) URL."}},
            "required": ["url"],
        },
    },
    {
        "name": "submit_forecast",
        "description": "Record the final forecast. Call exactly once, when research is done.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "probability_percent": {"type": "NUMBER", "description": "Chance of YES, between 1 and 99."},
                "summary": {"type": "STRING", "description": "Two or three sentences of reasoning."},
                "key_evidence": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Up to four facts that moved the forecast."},
            },
            "required": ["probability_percent", "summary"],
        },
    },
]
TOOL_DESCRIPTIONS = {decl["name"]: decl["description"] for decl in TOOL_DECLARATIONS}


@dataclass(frozen=True)
class Harness:
    """How the loop behaves around the model.

    `v1` is the first version, kept so its traces can be reproduced and
    compared. Each later switch exists because of something a trace showed.
    """

    name: str = "v1"
    max_steps: int = 12
    page_chars: int = 20000
    news_limit: int = 8
    # Where search_news gets headlines: "google" or "mixed" (see tools.search_news).
    news_source: str = "google"
    # A page with less readable text than this is a failed read_page call.
    min_page_chars: int = 0
    # Mark a failed tool call as an error on its span (not only in the text
    # handed back to the model).
    mark_tool_errors: bool = False
    # Refuse URLs known to be unreadable, and say why, without fetching them.
    block_unreadable_urls: bool = False
    # Answer an identical repeated tool call from memory.
    reuse_identical_calls: bool = False
    # Tell the model when a search came back nearly empty and how to widen it.
    hint_thin_results: bool = False
    # Run submit_forecast as a real, traced tool that rejects malformed
    # arguments so the model can correct them.
    validate_submit: bool = False
    # Give up on a model request after this many seconds and retry it.
    request_timeout: float | None = None
    # Research tool calls allowed per turn. The model is told the budget and
    # how much is left after every call.
    max_research_calls: int | None = None
    # When the budget or the step limit is reached, allow only submit_forecast
    # on the next request instead of ending the run without an answer.
    force_final_answer: bool = False
    # Refuse a search that rewords searches already made (see similar_queries).
    stop_search_loops: bool = False
    # Once the model has had a turn to use a page, keep only this many
    # characters of it in the history that is resent on every later request.
    trim_read_pages: int | None = None
    # Refuse to fetch a URL that appears nowhere in the conversation: no tool
    # returned it and the user did not give it, so the model made it up.
    refuse_invented_urls: bool = False


HARNESSES = {
    "v1": Harness(),
    # v1 behaviour, but failures are visible in the trace.
    "v1.1": Harness(name="v1.1", min_page_chars=200, mark_tool_errors=True),
    "v2": Harness(
        name="v2",
        news_source="mixed",
        min_page_chars=200,
        mark_tool_errors=True,
        block_unreadable_urls=True,
        reuse_identical_calls=True,
        hint_thin_results=True,
        validate_submit=True,
        request_timeout=30.0,
    ),
}
HARNESSES["v3"] = replace(
    HARNESSES["v2"],
    name="v3",
    page_chars=8000,
    max_research_calls=8,
    force_final_answer=True,
    stop_search_loops=True,
    trim_read_pages=1500,
)
HARNESSES["v4"] = replace(HARNESSES["v3"], name="v4", refuse_invented_urls=True)


@dataclass
class Usage:
    model_calls: int = 0
    failed_model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    backoff_seconds: float = 0.0

    def add(self, response: Any) -> None:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return
        self.input_tokens += (meta.prompt_token_count or 0) + (getattr(meta, "tool_use_prompt_token_count", 0) or 0)
        self.output_tokens += (meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    ok: bool
    error: str | None = None
    reused: bool = False
    seconds: float = 0.0
    result_chars: int = 0


@dataclass
class Forecast:
    question: str
    probability: float | None
    summary: str
    key_evidence: list[str]
    outcome: str  # "forecast", "reply" (a follow-up answered in words), "no_answer", "step_limit"
    steps: int
    tool_calls: list[ToolCall]
    usage: Usage
    seconds: float
    harness: str
    model: str
    reply: str = ""


@dataclass
class Session:
    """One conversation about one question; follow-up turns share its history."""

    question: str
    conversation_id: str
    contents: list = field(default_factory=list)
    turns: int = 0


def conversation_id_for(question: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:48]
    return f"q-{slug}-{int(time.time())}"


_RETRY_HINT = re.compile(r"retry in ([0-9.]+)\s*s", re.IGNORECASE)


def retry_delay(error: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None when the error is not retryable."""
    code = getattr(error, "code", None)
    if code not in (429, 500, 503, 504):
        return None
    message = str(error)
    if code == 429 and "per day" in message.lower():
        return None
    hint = _RETRY_HINT.search(message)
    if hint:
        return min(float(hint.group(1)) + 1.0, 60.0)
    return min(2.0 * (2 ** attempt), 30.0)


class Agent:
    def __init__(
        self,
        client: Any,
        model: str = DEFAULT_MODEL,
        harness: Harness | None = None,
        sleep: Callable[[float], None] = time.sleep,
        tool_functions: dict[str, Callable[..., Any]] | None = None,
        on_event: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.harness = harness or Harness()
        self.sleep = sleep
        self.on_event = on_event or (lambda kind, data: None)
        self.tool_functions = tool_functions or {
            "search_news": lambda query: tools.search_news(
                query, limit=self.harness.news_limit, source=self.harness.news_source
            ),
            "search_markets": tools.search_markets,
            "read_page": lambda url: tools.read_page(
                url, max_chars=self.harness.page_chars, min_chars=self.harness.min_page_chars
            ),
        }
        self.tool_functions.setdefault("submit_forecast", validate_forecast)

    # ------------------------------------------------------------------ #
    # model
    # ------------------------------------------------------------------ #

    def _config(self, final_only: bool = False) -> types.GenerateContentConfig:
        system = SYSTEM_PROMPT.format(today=date.today().isoformat())
        if self.harness.max_research_calls:
            system += BUDGET_PROMPT.format(budget=self.harness.max_research_calls)
        tool_config = None
        if final_only:
            tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY", allowed_function_names=["submit_forecast"]
                )
            )
        http_options = None
        if self.harness.request_timeout:
            http_options = types.HttpOptions(timeout=int(self.harness.request_timeout * 1000))
        return types.GenerateContentConfig(
            http_options=http_options,
            system_instruction=system,
            tool_config=tool_config,
            tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def _ask_model(self, contents: list, usage: Usage, final_only: bool = False, max_attempts: int = 4) -> Any:
        for attempt in range(max_attempts):
            usage.model_calls += 1
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents, config=self._config(final_only)
                )
            except Exception as error:
                usage.failed_model_calls += 1
                timed_out = "Timeout" in type(error).__name__
                if timed_out:
                    reason, delay = "timeout", 1.0
                elif isinstance(error, errors.APIError):
                    reason, delay = f"http_{error.code}", retry_delay(error, attempt)
                else:
                    raise
                if delay is None or attempt == max_attempts - 1:
                    raise
                self.on_event("backoff", {"reason": reason, "seconds": delay})
                with tracing.wait_span(reason, delay):
                    self.sleep(delay)
                usage.backoff_seconds += delay
                continue
            usage.add(response)
            return response
        raise RuntimeError("unreachable")

    # ------------------------------------------------------------------ #
    # tools
    # ------------------------------------------------------------------ #

    def _run_tool(self, name: str, arguments: dict, memo: dict, history: list | None = None) -> tuple[dict, ToolCall]:
        """Run one tool call. Returns (what the model is told, a record of it).

        `history` is the conversation so far, used to tell found URLs from invented ones.
        """
        key = (name, json.dumps(arguments, sort_keys=True))
        started = time.monotonic()
        with tracing.tool_span(name, TOOL_DESCRIPTIONS.get(name, ""), arguments, self.harness.name) as span:
            reused = self.harness.reuse_identical_calls and key in memo
            error_kind = None
            if reused:
                earlier_payload, error_kind = memo[key]
                payload = {"note": "You already made this exact call. Same result as before.", **earlier_payload}
                span.set_attribute("oddsdesk.tool.reused", True)
            else:
                try:
                    function = self.tool_functions.get(name)
                    if function is None:
                        raise tools.ToolError("unknown_tool", f"no tool named {name}")
                    if (
                        name == "read_page"
                        and self.harness.block_unreadable_urls
                        and (reason := tools.unreadable_reason(str(arguments.get("url", ""))))
                    ):
                        raise tools.ToolError("unreadable_url", reason)
                    if (
                        name == "read_page"
                        and self.harness.refuse_invented_urls
                        and str(arguments.get("url", "")).rstrip(_URL_TAIL) not in known_urls(history or [])
                    ):
                        raise tools.ToolError(
                            "invented_url",
                            "not fetched: no search returned this url. Only open a url copied exactly from a "
                            "result. A headline without a url cannot be opened; use the headline itself.",
                        )
                    if self.harness.stop_search_loops and name in ("search_news", "search_markets"):
                        query = str(arguments.get("query", ""))
                        earlier = [past for past in memo.setdefault(("queries", name), []) if similar_queries(past, query)]
                        if len(earlier) >= 2:
                            raise tools.ToolError(
                                "search_loop",
                                f"not run: this rewords {len(earlier)} earlier searches ({'; '.join(earlier[:3])}). "
                                "Read a page from those results or submit your forecast.",
                            )
                        memo[("queries", name)].append(query)
                    result = function(**arguments)
                    payload = {"result": result}
                    if (
                        self.harness.hint_thin_results
                        and name in ("search_news", "search_markets")
                        and isinstance(result, list)
                        and len(result) <= 1
                    ):
                        payload["note"] = (
                            "Almost nothing matched. Search again with fewer, plainer keywords: "
                            "no quotation marks, no dates."
                        )
                except tools.ToolError as error:
                    error_kind = error.kind
                    payload = {"error": f"{error.kind}: {error}"}
                except TypeError as error:
                    error_kind = "bad_arguments"
                    payload = {"error": f"bad_arguments: {error}"}
                memo[key] = (payload, error_kind)
            text = json.dumps(payload, ensure_ascii=False)
            span.set_attribute("gen_ai.tool.call.result", text[:8000])
            span.set_attribute("oddsdesk.tool.result_chars", len(text))
            if error_kind and self.harness.mark_tool_errors:
                span.status = "error"
                span.set_attribute("error.type", error_kind)
        record = ToolCall(
            name=name,
            arguments=arguments,
            ok=error_kind is None,
            error=error_kind,
            reused=reused,
            seconds=time.monotonic() - started,
            result_chars=len(text),
        )
        self.on_event("tool", {"name": name, "arguments": arguments, "ok": record.ok, "error": error_kind, "reused": reused, "chars": len(text)})
        return payload, record

    # ------------------------------------------------------------------ #
    # loop
    # ------------------------------------------------------------------ #

    def start(self, question: str) -> Session:
        return Session(question=question, conversation_id=conversation_id_for(question))

    def run(self, session: Session, message: str | None = None) -> Forecast:
        """Run one turn: the first forecast, or a follow-up message."""
        text = message or f"Question: {session.question}"
        session.turns += 1
        tracing.set_conversation(session.conversation_id)
        started = time.monotonic()
        usage = Usage()
        calls: list[ToolCall] = []
        memo: dict = {}
        answer: dict | None = None
        reply_text = ""
        outcome = "step_limit"
        steps = 0
        contents = session.contents
        contents.append(types.Content(role="user", parts=[types.Part(text=text)]))

        with tracing.agent_span(self.model, self.harness.name, text) as span:
            span.set_attribute("oddsdesk.turn", session.turns)
            nudged = False
            budget = self.harness.max_research_calls
            while steps < self.harness.max_steps:
                steps += 1
                if self.harness.trim_read_pages:
                    trim_read_pages(contents, self.harness.trim_read_pages)
                research_calls = sum(1 for call in calls if call.name != "submit_forecast")
                final_only = self.harness.force_final_answer and (
                    steps == self.harness.max_steps or (budget is not None and research_calls >= budget)
                )
                response = self._ask_model(contents, usage, final_only=final_only)
                candidate = response.candidates[0] if response.candidates else None
                content = candidate.content if candidate else None
                parts = list(content.parts or []) if content else []
                function_calls = [part.function_call for part in parts if part.function_call]
                if content is not None and parts:
                    contents.append(content)
                self.on_event("model", {"step": steps, "calls": [call.name for call in function_calls]})

                if not function_calls:
                    reply_text = "".join(part.text for part in parts if part.text and not part.thought).strip()
                    if session.turns > 1 and reply_text:
                        # A follow-up may be answered in words; no new forecast is needed.
                        outcome = "reply"
                        break
                    if nudged:
                        outcome = "no_answer"
                        break
                    nudged = True
                    contents.append(
                        types.Content(role="user", parts=[types.Part(text="Finish by calling submit_forecast.")])
                    )
                    continue

                reply_parts = []
                for call in function_calls:
                    arguments = dict(call.args or {})
                    if call.name == "submit_forecast" and not self.harness.validate_submit:
                        answer = arguments
                        payload = {"result": "recorded"}
                    elif call.name == "submit_forecast":
                        payload, record = self._run_tool(call.name, {"forecast": arguments}, memo)
                        calls.append(record)
                        if record.ok:
                            answer = arguments
                    else:
                        payload, record = self._run_tool(call.name, arguments, memo, contents)
                        calls.append(record)
                        if budget is not None:
                            used = sum(1 for made in calls if made.name != "submit_forecast")
                            payload = {**payload, "research_calls_left": max(0, budget - used)}
                    reply_parts.append(
                        types.Part(function_response=types.FunctionResponse(name=call.name, response=payload, id=call.id))
                    )
                contents.append(types.Content(role="user", parts=reply_parts))
                if answer is not None:
                    outcome = "forecast"
                    break

            probability = None
            if answer is not None:
                try:
                    probability = min(99.0, max(1.0, float(answer.get("probability_percent"))))
                except (TypeError, ValueError):
                    outcome = "no_answer"
            forecast = Forecast(
                question=session.question,
                probability=probability,
                summary=str((answer or {}).get("summary", "")),
                key_evidence=evidence_list((answer or {}).get("key_evidence")),
                outcome=outcome,
                steps=steps,
                tool_calls=calls,
                usage=usage,
                seconds=time.monotonic() - started,
                harness=self.harness.name,
                model=self.model,
                reply=reply_text if outcome == "reply" else "",
            )
            span.set_attributes(
                {
                    "oddsdesk.outcome": outcome,
                    "oddsdesk.steps": steps,
                    "oddsdesk.tool_calls": sum(1 for call in calls if call.name != "submit_forecast"),
                    "oddsdesk.tool_errors": sum(1 for call in calls if not call.ok),
                    "oddsdesk.repeated_tool_calls": count_repeats(calls),
                    # Run totals under our own names: the per-request gen_ai.usage.*
                    # values live on the chat spans and must not be counted twice.
                    "oddsdesk.input_tokens": usage.input_tokens,
                    "oddsdesk.output_tokens": usage.output_tokens,
                    "oddsdesk.model_calls": usage.model_calls,
                    "oddsdesk.failed_model_calls": usage.failed_model_calls,
                    "oddsdesk.backoff_seconds": usage.backoff_seconds,
                }
            )
            if probability is not None:
                span.set_attribute("oddsdesk.probability", probability)
                span.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": f"{probability:g}% YES. {forecast.summary}"}]}]
                    ),
                )
            if outcome == "reply":
                span.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": reply_text}]}]),
                )
            elif outcome != "forecast":
                span.status = "error"
                span.set_attribute("error.type", outcome)
        return forecast


def evidence_list(value: Any) -> list[str]:
    """key_evidence as a list of strings; models sometimes send one string."""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def count_repeats(calls: list[ToolCall]) -> int:
    """How many tool calls repeated an earlier call with identical arguments."""
    seen: set = set()
    repeats = 0
    for call in calls:
        key = (call.name, json.dumps(call.arguments, sort_keys=True))
        if key in seen:
            repeats += 1
        seen.add(key)
    return repeats


def validate_forecast(forecast: dict) -> str:
    """The submit_forecast tool: accept a well-formed forecast or say what is wrong."""
    unknown = sorted(set(forecast) - {"probability_percent", "summary", "key_evidence"})
    if "probability_percent" not in forecast:
        hint = f" Unexpected fields: {unknown}." if unknown else ""
        raise tools.ToolError(
            "bad_arguments", f"probability_percent is missing.{hint} Call submit_forecast again with exactly the declared fields."
        )
    try:
        value = float(forecast["probability_percent"])
    except (TypeError, ValueError) as exc:
        raise tools.ToolError("bad_arguments", "probability_percent must be a number between 1 and 99") from exc
    if not 0 <= value <= 100:
        raise tools.ToolError("bad_arguments", "probability_percent must be a number between 1 and 99")
    if not str(forecast.get("summary", "")).strip():
        raise tools.ToolError("bad_arguments", "summary is missing")
    return "recorded"


_URL = re.compile(r"https?://[^\s\"'<>]+")
_URL_TAIL = "/.,;:)"


def known_urls(contents: list) -> set[str]:
    """Every URL in the user's messages and the tool results (not in the model's own words)."""
    found: set[str] = set()
    for content in contents:
        if content.role != "user":
            continue
        for part in content.parts or []:
            text = part.text or ""
            if part.function_response is not None:
                text += json.dumps(part.function_response.response, ensure_ascii=False)
            found.update(url.rstrip(_URL_TAIL) for url in _URL.findall(text))
    return found


_QUERY_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "what", "how", "many",
    "did", "will", "by", "with", "from", "its", "current", "latest", "news", "update", "status",
}


def query_keywords(query: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", query.lower()) if word not in _QUERY_STOPWORDS}


def similar_queries(first: str, second: str, threshold: float = 0.6) -> bool:
    """True when two search queries share most of their keywords, whatever the wording."""
    a, b = query_keywords(first), query_keywords(second)
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= threshold


def trim_read_pages(contents: list, keep_chars: int) -> int:
    """Shorten read_page results the model has already had a turn to use.

    The last message is left alone (the model has not seen it yet). Returns the
    number of characters removed from the history.
    """
    removed = 0
    for content in contents[:-1]:
        for index, part in enumerate(content.parts or []):
            response = part.function_response
            if response is None or response.name != "read_page":
                continue
            result = (response.response or {}).get("result")
            if not isinstance(result, dict) or len(str(result.get("text", ""))) <= keep_chars:
                continue
            text = str(result["text"])
            removed += len(text) - keep_chars
            trimmed = {**result, "text": text[:keep_chars], "trimmed": "Shortened after you read it. Call read_page again for the full text."}
            content.parts[index] = types.Part(
                function_response=types.FunctionResponse(
                    name=response.name, id=response.id, response={**response.response, "result": trimmed}
                )
            )
    return removed

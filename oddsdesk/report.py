"""Summarise a local span log (the JSONL written next to what Sentry receives).

It answers the same questions the Sentry views answer, from the same spans:
how many model requests and tool calls a run made, what they cost in tokens,
which tool calls failed and which were repeats.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass
class RunStats:
    trace_id: str
    harness: str = "?"
    question: str = ""
    outcome: str = "?"
    seconds: float = 0.0
    model_requests: int = 0
    failed_model_requests: int = 0
    model_seconds: float = 0.0
    backoff_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    max_request_input_tokens: int = 0
    tool_calls: int = 0
    tool_seconds: float = 0.0
    tool_errors: int = 0
    silent_tool_errors: int = 0
    repeated_tool_calls: int = 0
    reused_tool_calls: int = 0
    tools: Counter = field(default_factory=Counter)
    error_kinds: Counter = field(default_factory=Counter)


def load_spans(path: str) -> list[dict]:
    spans = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                spans.append(json.loads(line))
    return spans


def _duration(span: dict) -> float:
    return float(span.get("end_timestamp", 0)) - float(span.get("start_timestamp", 0))


def _result_is_error(result: str) -> bool:
    return result.startswith('{"error"')


def summarise(spans: list[dict]) -> list[RunStats]:
    by_trace: dict[str, list[dict]] = defaultdict(list)
    for span in spans:
        by_trace[span["trace_id"]].append(span)

    runs = []
    for trace_id, trace_spans in by_trace.items():
        trace_spans.sort(key=lambda span: span.get("start_timestamp", 0))
        stats = RunStats(trace_id=trace_id)
        seen_calls: set = set()
        for span in trace_spans:
            attrs = span.get("attributes", {})
            op = attrs.get("sentry.op", "")
            if op == "gen_ai.invoke_agent":
                stats.harness = attrs.get("oddsdesk.harness", "?")
                stats.outcome = attrs.get("oddsdesk.outcome", "?")
                stats.seconds = _duration(span)
                try:
                    stats.question = json.loads(attrs.get("gen_ai.input.messages", "[]"))[0]["parts"][0]["content"]
                except (ValueError, LookupError, TypeError):
                    pass
            elif op == "gen_ai.chat":
                stats.model_requests += 1
                stats.model_seconds += _duration(span)
                if span.get("status") == "error":
                    stats.failed_model_requests += 1
                tokens_in = int(attrs.get("gen_ai.usage.input_tokens", 0) or 0)
                stats.input_tokens += tokens_in
                stats.output_tokens += int(attrs.get("gen_ai.usage.output_tokens", 0) or 0)
                stats.max_request_input_tokens = max(stats.max_request_input_tokens, tokens_in)
            elif op == "gen_ai.execute_tool":
                name = attrs.get("gen_ai.tool.name", "?")
                # submit_forecast is the answer, not research; count it apart.
                if name != "submit_forecast":
                    stats.tool_calls += 1
                stats.tool_seconds += _duration(span)
                stats.tools[name] += 1
                key = (name, attrs.get("gen_ai.tool.call.arguments", ""))
                if key in seen_calls:
                    stats.repeated_tool_calls += 1
                seen_calls.add(key)
                if attrs.get("oddsdesk.tool.reused"):
                    stats.reused_tool_calls += 1
                failed = _result_is_error(str(attrs.get("gen_ai.tool.call.result", "")))
                if failed:
                    stats.tool_errors += 1
                    stats.error_kinds[str(attrs.get("gen_ai.tool.call.result", ""))[11:].split(":")[0]] += 1
                    if span.get("status") != "error":
                        stats.silent_tool_errors += 1
            elif op == "oddsdesk.backoff":
                stats.backoff_seconds += _duration(span)
        if stats.model_requests or stats.tool_calls:
            runs.append(stats)
    return runs


def format_report(runs: list[RunStats]) -> str:
    lines = []
    header = f"{'harness':8} {'outcome':10} {'secs':>6} {'model':>5} {'fail':>4} {'tools':>5} {'err':>3} {'silent':>6} {'repeat':>6} {'in tok':>8} {'out tok':>7} {'peak in':>8}  question"
    lines.append(header)
    lines.append("-" * len(header))
    for run in runs:
        lines.append(
            f"{run.harness:8} {run.outcome:10} {run.seconds:6.1f} {run.model_requests:5d} {run.failed_model_requests:4d} "
            f"{run.tool_calls:5d} {run.tool_errors:3d} {run.silent_tool_errors:6d} {run.repeated_tool_calls:6d} "
            f"{run.input_tokens:8d} {run.output_tokens:7d} {run.max_request_input_tokens:8d}  {run.question[:60]}"
        )
    by_harness: dict[str, list[RunStats]] = defaultdict(list)
    for run in runs:
        by_harness[run.harness].append(run)
    lines.append("")
    lines.append("Per harness (mean per run):")
    for harness, group in sorted(by_harness.items()):
        count = len(group)

        def mean(getter) -> float:
            return sum(getter(run) for run in group) / count

        errors = Counter()
        for run in group:
            errors.update(run.error_kinds)
        lines.append(
            f"  {harness}: {count} runs, {sum(1 for r in group if r.outcome == 'forecast')} answered, "
            f"{mean(lambda r: r.seconds):.1f}s, {mean(lambda r: r.model_requests):.1f} model requests, "
            f"{mean(lambda r: r.tool_calls):.1f} tool calls ({mean(lambda r: r.tool_errors):.1f} failed, "
            f"{mean(lambda r: r.repeated_tool_calls):.1f} repeated), "
            f"{mean(lambda r: r.input_tokens):.0f} input / {mean(lambda r: r.output_tokens):.0f} output tokens"
        )
        lines.append(
            f"      time: model {mean(lambda r: r.model_seconds):.1f}s, tools {mean(lambda r: r.tool_seconds):.1f}s, "
            f"backoff {mean(lambda r: r.backoff_seconds):.1f}s; tool errors by kind: {dict(errors) or 'none'}"
        )
    return "\n".join(lines)

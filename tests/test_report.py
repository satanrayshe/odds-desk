from oddsdesk import report


def span(trace, op, start, end, status="ok", **attributes):
    return {"trace_id": trace, "span_id": f"{op}{start}", "status": status, "start_timestamp": start, "end_timestamp": end,
            "attributes": {"sentry.op": op, **attributes}}


def test_summarise_counts_requests_tools_repeats_and_silent_errors():
    spans = [
        span("t1", "gen_ai.invoke_agent", 0, 10, **{"oddsdesk.harness": "v1", "oddsdesk.outcome": "forecast",
             "gen_ai.input.messages": '[{"role":"user","parts":[{"type":"text","content":"Question: Q?"}]}]'}),
        span("t1", "gen_ai.chat", 0, 1, **{"gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 5}),
        span("t1", "gen_ai.chat", 1, 2, status="error"),
        span("t1", "oddsdesk.backoff", 2, 4),
        span("t1", "gen_ai.chat", 4, 5, **{"gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 7}),
        span("t1", "gen_ai.execute_tool", 5, 6, **{"gen_ai.tool.name": "read_page", "gen_ai.tool.call.arguments": '{"url": "u"}',
             "gen_ai.tool.call.result": '{"error": "http_403: HTTP 403"}'}),
        span("t1", "gen_ai.execute_tool", 6, 7, status="error", **{"gen_ai.tool.name": "read_page", "gen_ai.tool.call.arguments": '{"url": "u"}',
             "gen_ai.tool.call.result": '{"error": "http_403: HTTP 403"}'}),
        span("t1", "gen_ai.execute_tool", 7, 8, **{"gen_ai.tool.name": "submit_forecast", "gen_ai.tool.call.arguments": "{}",
             "gen_ai.tool.call.result": '{"result": "recorded"}'}),
    ]
    (run,) = report.summarise(spans)
    assert run.harness == "v1" and run.question == "Question: Q?" and run.seconds == 10
    assert (run.model_requests, run.failed_model_requests) == (3, 1)
    assert (run.input_tokens, run.output_tokens, run.max_request_input_tokens) == (400, 12, 300)
    assert run.backoff_seconds == 2
    assert (run.tool_calls, run.tool_errors, run.silent_tool_errors, run.repeated_tool_calls) == (2, 2, 1, 1)
    assert run.error_kinds == {"http_403": 2}
    assert "v1: 1 runs, 1 answered" in report.format_report([run])

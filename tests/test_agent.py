import json

import pytest

from oddsdesk import tools, tracing
from oddsdesk.agent import HARNESSES, Agent, Harness, count_repeats, retry_delay, ToolCall

from .fakes import FakeClient, api_error, call, reply, text

SUBMIT = call("submit_forecast", probability_percent=30, summary="Because.", key_evidence=["a"])


@pytest.fixture(autouse=True)
def spans(tmp_path):
    log = tmp_path / "spans.jsonl"
    tracing.init(span_log=str(log))

    def read():
        tracing.flush()
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return read


def make_agent(script, harness=None, tool_functions=None):
    functions = tool_functions or {
        "search_news": lambda query: [{"title": f"about {query}"}],
        "search_markets": lambda query: [],
        "read_page": lambda url: {"url": url, "text": "page text " * 50},
    }
    client = FakeClient(script)
    return Agent(client, harness=harness or Harness(), sleep=lambda seconds: None, tool_functions=functions), client


def by_op(spans, op):
    return [span for span in spans if span["attributes"].get("sentry.op") == op]


def test_run_ends_with_forecast_and_emits_agent_and_tool_spans(spans):
    agent, client = make_agent([reply(call("search_news", query="x")), reply(SUBMIT)])
    forecast = agent.run(agent.start("Will x happen?"))
    assert forecast.outcome == "forecast"
    assert forecast.probability == 30
    assert forecast.steps == 2
    assert [c.name for c in forecast.tool_calls] == ["search_news"]
    assert forecast.usage.input_tokens == 200

    recorded = spans()
    (agent_span,) = by_op(recorded, "gen_ai.invoke_agent")
    (tool,) = by_op(recorded, "gen_ai.execute_tool")
    assert agent_span["attributes"]["gen_ai.agent.name"] == "odds-desk"
    assert agent_span["attributes"]["oddsdesk.outcome"] == "forecast"
    assert agent_span["attributes"]["oddsdesk.probability"] == 30
    assert tool["parent_span_id"] == agent_span["span_id"]
    assert tool["attributes"]["gen_ai.tool.name"] == "search_news"
    assert json.loads(tool["attributes"]["gen_ai.tool.call.arguments"]) == {"query": "x"}
    assert tool["attributes"]["gen_ai.conversation.id"].startswith("q-will-x-happen")


def test_tool_result_is_sent_back_to_the_model():
    agent, client = make_agent([reply(call("search_news", query="x")), reply(SUBMIT)])
    agent.run(agent.start("Q?"))
    second_request = client.models.requests[1]
    response_part = second_request[-1].parts[0].function_response
    assert response_part.name == "search_news"
    assert response_part.response == {"result": [{"title": "about x"}]}


def failing_page(url):
    raise tools.ToolError("http_403", "HTTP 403")


def test_v1_tool_failure_reaches_model_but_span_stays_ok(spans):
    agent, client = make_agent(
        [reply(call("read_page", url="https://x.test/a")), reply(SUBMIT)],
        tool_functions={"read_page": failing_page},
    )
    forecast = agent.run(agent.start("Q?"))
    assert forecast.tool_calls[0].error == "http_403"
    assert client.models.requests[1][-1].parts[0].function_response.response == {"error": "http_403: HTTP 403"}
    (tool,) = by_op(spans(), "gen_ai.execute_tool")
    assert tool["status"] == "ok"


def test_marked_tool_failure_sets_error_status_and_type(spans):
    agent, _ = make_agent(
        [reply(call("read_page", url="https://x.test/a")), reply(SUBMIT)],
        harness=Harness(name="t", mark_tool_errors=True),
        tool_functions={"read_page": failing_page},
    )
    agent.run(agent.start("Q?"))
    (tool,) = by_op(spans(), "gen_ai.execute_tool")
    assert tool["status"] == "error"
    assert tool["attributes"]["error.type"] == "http_403"


def test_unknown_tool_and_bad_arguments_are_reported_not_raised():
    agent, client = make_agent([reply(call("teleport", to="mars"), call("search_news", q="x")), reply(SUBMIT)])
    forecast = agent.run(agent.start("Q?"))
    assert [c.error for c in forecast.tool_calls] == ["unknown_tool", "bad_arguments"]


def test_identical_call_reused_when_enabled():
    counter = {"n": 0}

    def news(query):
        counter["n"] += 1
        return [{"title": "t"}]

    script = [reply(call("search_news", query="x")), reply(call("search_news", query="x")), reply(SUBMIT)]
    agent, client = make_agent(script, harness=Harness(name="t", reuse_identical_calls=True), tool_functions={"search_news": news})
    forecast = agent.run(agent.start("Q?"))
    assert counter["n"] == 1
    assert forecast.tool_calls[1].reused is True
    assert "already made this exact call" in client.models.requests[2][-1].parts[0].function_response.response["note"]


def test_text_only_answer_gets_one_nudge_then_gives_up(spans):
    agent, client = make_agent([reply(text("I think 40%")), reply(text("Still 40%"))])
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "no_answer"
    assert forecast.probability is None
    assert "submit_forecast" in client.models.requests[1][-1].parts[0].text
    (agent_span,) = by_op(spans(), "gen_ai.invoke_agent")
    assert agent_span["status"] == "error"
    assert agent_span["attributes"]["error.type"] == "no_answer"


def test_step_limit():
    script = [reply(call("search_news", query=f"q{i}")) for i in range(3)]
    agent, _ = make_agent(script, harness=Harness(name="t", max_steps=3))
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "step_limit"
    assert forecast.steps == 3


def test_rate_limit_is_retried_with_a_backoff_span(spans):
    agent, _ = make_agent([api_error(429, "Please retry in 7.5s."), reply(SUBMIT)])
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "forecast"
    assert forecast.usage.model_calls == 2
    assert forecast.usage.failed_model_calls == 1
    assert forecast.usage.backoff_seconds == 8.5
    (backoff,) = by_op(spans(), "oddsdesk.backoff")
    assert backoff["attributes"]["oddsdesk.backoff.reason"] == "http_429"


def test_non_retryable_error_is_raised():
    agent, _ = make_agent([api_error(400, "bad request")])
    with pytest.raises(Exception):
        agent.run(agent.start("Q?"))


def test_retry_delay_rules():
    assert retry_delay(api_error(429, "retry in 12s"), 0) == 13.0
    assert retry_delay(api_error(429, "quota exceeded: requests per day"), 0) is None
    assert retry_delay(api_error(503, "overloaded"), 0) == 2.0
    assert retry_delay(api_error(503, "overloaded"), 3) == 16.0
    assert retry_delay(api_error(504, "Deadline expired"), 1) == 4.0
    assert retry_delay(api_error(404, "nope"), 0) is None


def test_follow_up_turn_shares_history_and_conversation(spans):
    agent, client = make_agent([reply(SUBMIT), reply(call("submit_forecast", probability_percent=55, summary="Updated."))])
    session = agent.start("Q?")
    agent.run(session)
    second = agent.run(session, "What if the deadline slips a month?")
    assert second.probability == 55
    assert len(client.models.requests[1]) > len(client.models.requests[0])
    agent_spans = by_op(spans(), "gen_ai.invoke_agent")
    assert len({span["trace_id"] for span in agent_spans}) == 2
    assert len({span["attributes"]["gen_ai.conversation.id"] for span in agent_spans}) == 1
    assert sorted(span["attributes"]["oddsdesk.turn"] for span in agent_spans) == [1, 2]


def test_probability_is_clamped():
    agent, _ = make_agent([reply(call("submit_forecast", probability_percent=100, summary="Sure."))])
    assert agent.run(agent.start("Q?")).probability == 99


def test_count_repeats():
    calls = [ToolCall("a", {"q": 1}, True), ToolCall("a", {"q": 1}, True), ToolCall("a", {"q": 2}, True), ToolCall("a", {"q": 1}, True)]
    assert count_repeats(calls) == 2


def test_every_named_harness_has_matching_name():
    for name, harness in HARNESSES.items():
        assert harness.name == name


def test_v2_rejects_malformed_submit_then_accepts_the_retry(spans):
    bad = call("submit_forecast", **{"summary": "Because.", "1,probability_percent": 95})
    agent, client = make_agent([reply(bad), reply(SUBMIT)], harness=HARNESSES["v2"])
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "forecast"
    assert forecast.probability == 30
    told = client.models.requests[1][-1].parts[0].function_response.response["error"]
    assert "probability_percent is missing" in told and "1,probability_percent" in told
    submits = [s for s in by_op(spans(), "gen_ai.execute_tool") if s["attributes"]["gen_ai.tool.name"] == "submit_forecast"]
    assert sorted(s["status"] for s in submits) == ["error", "ok"]


def test_v1_drops_a_malformed_submit():
    bad = call("submit_forecast", **{"summary": "Because.", "1,probability_percent": 95})
    agent, _ = make_agent([reply(bad)])
    assert agent.run(agent.start("Q?")).outcome == "no_answer"


def test_v2_refuses_google_news_links_without_fetching(spans):
    fetched = []
    agent, client = make_agent(
        [reply(call("read_page", url="https://news.google.com/rss/articles/CBMi?oc=5")), reply(SUBMIT)],
        harness=HARNESSES["v2"],
        tool_functions={"read_page": lambda url: fetched.append(url)},
    )
    forecast = agent.run(agent.start("Q?"))
    assert fetched == []
    assert forecast.tool_calls[0].error == "unreadable_url"
    tool = [s for s in by_op(spans(), "gen_ai.execute_tool") if s["attributes"]["gen_ai.tool.name"] == "read_page"][0]
    assert tool["status"] == "error" and tool["attributes"]["error.type"] == "unreadable_url"


def test_thin_search_gets_a_hint_in_v2_only():
    functions = {"search_news": lambda query: []}
    agent, client = make_agent([reply(call("search_news", query='"x" 2026')), reply(SUBMIT)], harness=HARNESSES["v2"], tool_functions=dict(functions))
    agent.run(agent.start("Q?"))
    assert "plainer keywords" in client.models.requests[1][-1].parts[0].function_response.response["note"]
    agent, client = make_agent([reply(call("search_news", query='"x" 2026')), reply(SUBMIT)], tool_functions=dict(functions))
    agent.run(agent.start("Q?"))
    assert "note" not in client.models.requests[1][-1].parts[0].function_response.response


def test_request_timeout_is_retried(spans):
    class ReadTimeout(Exception):
        pass

    agent, _ = make_agent([ReadTimeout("slow"), reply(SUBMIT)], harness=HARNESSES["v2"])
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "forecast"
    assert forecast.usage.failed_model_calls == 1
    (backoff,) = by_op(spans(), "oddsdesk.backoff")
    assert backoff["attributes"]["oddsdesk.backoff.reason"] == "timeout"


def test_similar_queries():
    from oddsdesk.agent import similar_queries

    assert similar_queries("S&P 500 current level December 2026", "S&P 500 current index value December 11 2026")
    assert similar_queries('"S&P 500" closing value December 10 2026', "What was the S&P 500 index close on December 10 2026?")
    assert not similar_queries("Waymo Marin County expansion", "California robotaxi permit rules")
    assert not similar_queries("", "anything")


def test_v3_refuses_third_reworded_search_and_marks_it(spans):
    ran = []
    script = [
        reply(call("search_news", query="S&P 500 close December 10 2026")),
        reply(call("search_news", query="what was the S&P 500 closing price December 10 2026")),
        reply(call("search_news", query='"S&P 500" "December 10" 2026 close level')),
        reply(SUBMIT),
    ]
    agent, client = make_agent(script, harness=HARNESSES["v3"], tool_functions={"search_news": lambda query: ran.append(query) or [{"title": "a"}, {"title": "b"}]})
    forecast = agent.run(agent.start("Q?"))
    assert len(ran) == 2
    assert forecast.tool_calls[2].error == "search_loop"
    told = client.models.requests[3][-1].parts[0].function_response.response
    assert "rewords 2 earlier searches" in told["error"]
    loops = [s for s in by_op(spans(), "gen_ai.execute_tool") if s["attributes"].get("error.type") == "search_loop"]
    assert len(loops) == 1 and loops[0]["status"] == "error"


def test_v3_tells_the_model_its_remaining_budget():
    agent, client = make_agent([reply(call("search_news", query="x")), reply(SUBMIT)], harness=HARNESSES["v3"])
    agent.run(agent.start("Q?"))
    assert client.models.requests[1][-1].parts[0].function_response.response["research_calls_left"] == 7


def test_v3_forces_an_answer_when_the_budget_is_spent():
    from dataclasses import replace

    configs = []
    harness = replace(HARNESSES["v3"], max_research_calls=2)
    script = [reply(call("search_news", query="alpha")), reply(call("search_markets", query="beta")), reply(SUBMIT)]
    agent, client = make_agent(script, harness=harness)
    original = client.models.generate_content

    def spy(*, model, contents, config):
        configs.append(config)
        return original(model=model, contents=contents, config=config)

    client.models.generate_content = spy
    forecast = agent.run(agent.start("Q?"))
    assert forecast.outcome == "forecast"
    assert [config.tool_config is not None for config in configs] == [False, False, True]
    assert configs[2].tool_config.function_calling_config.allowed_function_names == ["submit_forecast"]
    assert "at most 2 research tool calls" in configs[0].system_instruction


def test_v3_trims_a_page_only_after_the_model_has_seen_it():
    page = {"url": "u", "text": "x" * 5000}
    script = [reply(call("read_page", url="https://a.test/1")), reply(call("search_news", query="x")), reply(SUBMIT)]
    agent, client = make_agent(script, harness=HARNESSES["v3"], tool_functions={"read_page": lambda url: dict(page), "search_news": lambda query: [1, 2]})
    agent.run(agent.start("Q?"))

    def page_text(request):
        for content in request:
            for part in content.parts or []:
                if part.function_response and part.function_response.name == "read_page":
                    return part.function_response.response["result"]["text"]

    assert len(page_text(client.models.requests[1])) == 5000
    assert len(page_text(client.models.requests[2])) == 1500


def test_follow_up_can_be_answered_in_words(spans):
    agent, client = make_agent([reply(SUBMIT), reply(text("A launch date from the company."))])
    session = agent.start("Q?")
    agent.run(session)
    second = agent.run(session, "What would change your mind?")
    assert second.outcome == "reply"
    assert second.reply == "A launch date from the company."
    assert second.probability is None
    turn_two = [s for s in by_op(spans(), "gen_ai.invoke_agent") if s["attributes"]["oddsdesk.turn"] == 2][0]
    assert turn_two["status"] == "ok"
    assert "A launch date" in turn_two["attributes"]["gen_ai.output.messages"]


def test_key_evidence_sent_as_one_string_stays_one_item():
    agent, _ = make_agent([reply(call("submit_forecast", probability_percent=12, summary="S.", key_evidence="Markets say 12%."))])
    assert agent.run(agent.start("Q?")).key_evidence == ["Markets say 12%."]


def test_v4_refuses_a_url_no_tool_returned_and_does_not_fetch_it(spans):
    fetched = []
    functions = {
        "search_news": lambda query: [{"title": "Waymo expands", "source": "KTVU"}, {"title": "b", "url": "https://real.example/b"}],
        "read_page": lambda url: fetched.append(url) or {"url": url, "text": "page text " * 50},
    }
    script = [
        reply(call("search_news", query="waymo")),
        reply(call("read_page", url="https://www.ktvu.com/news/waymo-expands")),
        reply(call("read_page", url="https://real.example/b")),
        reply(SUBMIT),
    ]
    agent, _ = make_agent(script, harness=HARNESSES["v4"], tool_functions=functions)
    forecast = agent.run(agent.start("Will x happen?"))
    assert fetched == ["https://real.example/b"]
    assert [c.error for c in forecast.tool_calls if c.name == "read_page"] == ["invented_url", None]
    refused = [s for s in by_op(spans(), "gen_ai.execute_tool") if s["attributes"].get("error.type") == "invented_url"]
    assert len(refused) == 1 and refused[0]["status"] == "error"


def test_v4_can_read_a_url_the_user_gave_or_an_earlier_turn_found():
    fetched = []
    functions = {
        "search_news": lambda query: [{"title": "a", "url": "https://real.example/a"}, {"title": "b"}],
        "read_page": lambda url: fetched.append(url) or {"url": url, "text": "page text " * 50},
    }
    script = [
        reply(call("search_news", query="q")), reply(SUBMIT),
        reply(call("read_page", url="https://real.example/a")), reply(call("read_page", url="https://user.example/c")), reply(SUBMIT),
    ]
    agent, _ = make_agent(script, harness=HARNESSES["v4"], tool_functions=functions)
    session = agent.start("Will x happen?")
    agent.run(session)
    agent.run(session, "Read https://user.example/c too.")
    assert fetched == ["https://real.example/a", "https://user.example/c"]


def test_v4_does_not_accept_a_shortened_form_of_a_known_url():
    functions = {"search_news": lambda query: [{"title": "a", "url": "https://real.example/a/long-story"}, {"title": "b"}], "read_page": lambda url: {"text": "x"}}
    script = [reply(call("search_news", query="q")), reply(call("read_page", url="https://real.example/a")), reply(SUBMIT)]
    agent, _ = make_agent(script, harness=HARNESSES["v4"], tool_functions=functions)
    assert [c.error for c in agent.run(agent.start("Q?")).tool_calls][1] == "invented_url"


def test_tool_spans_carry_the_harness_version(spans):
    agent, _ = make_agent([reply(call("search_news", query="x")), reply(SUBMIT)], harness=HARNESSES["v3"])
    agent.run(agent.start("Q?"))
    assert {s["attributes"].get("oddsdesk.harness") for s in by_op(spans(), "gen_ai.execute_tool")} == {"v3"}


def test_a_refused_call_repeated_from_memory_is_still_an_error(spans):
    def failing(url):
        raise tools.ToolError("http_404", "HTTP 404")

    again = call("read_page", url="https://real.example/a")
    functions = {"search_news": lambda query: [{"title": "a", "url": "https://real.example/a"}, {"title": "b"}], "read_page": failing}
    agent, _ = make_agent([reply(call("search_news", query="q")), reply(again), reply(again), reply(SUBMIT)], harness=HARNESSES["v4"], tool_functions=functions)
    forecast = agent.run(agent.start("Q?"))
    assert [c.error for c in forecast.tool_calls if c.name == "read_page"] == ["http_404", "http_404"]
    pages = [s for s in by_op(spans(), "gen_ai.execute_tool") if s["attributes"]["gen_ai.tool.name"] == "read_page"]
    assert [s["status"] for s in pages] == ["error", "error"]

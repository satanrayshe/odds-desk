# Odds Desk

[![tests](https://github.com/satanrayshe/odds-desk/actions/workflows/tests.yml/badge.svg)](https://github.com/satanrayshe/odds-desk/actions/workflows/tests.yml)

A small forecasting research agent. You give it a yes/no question about a future event. It searches the news and prediction markets, reads pages when a headline is not enough, and answers with a probability and the evidence behind it. Every run is traced with [Sentry Agent Tracing](https://docs.sentry.io/product/agents/getting-started/): one span for the agent run, one for each model request and one for each tool call.

![A read_page span in Sentry marked invented_url: the model made up a link and the harness refused it](docs/invented-url.png)

```
$ python -m oddsdesk forecast "Will Waymo One expand its SF Bay Area service area to Marin County by December 31, 2026?"
  step 1: model asked for search_news
    search_news('Waymo One expansion Marin County 2026') -> ok, 1301 chars
  step 2: model asked for read_page
    read_page('https://www.ktvu.com/news/waymo-receives-approval-to-expand-services-a') -> FAILED (invented_url), 182 chars
  step 3: model asked for search_news
    search_news('Waymo expansion 18 counties list Marin County') -> ok, 122 chars
  step 4: model asked for search_news
    search_news('Waymo California 18 counties expansion list') -> ok, 1237 chars
  step 5: model asked for read_page
    read_page('https://www.mercurynews.com/2026/08/18/is-your-california-city-on-the-') -> FAILED (invented_url), 182 chars
  step 6: model asked for search_markets
    search_markets('Waymo Marin County 2026') -> ok, 530 chars
  step 7: model asked for read_page
    read_page('https://manifold.markets/Putcallparity/will-waymo-one-expand-its-sf-ba') -> ok, 6036 chars
  step 8: model asked for submit_forecast
    submit_forecast('5') -> ok, 22 chars

Forecast: 5% YES
There is no evidence of an imminent expansion of Waymo into Marin County. Prediction markets consistently assign a very low probability to this event, and there are no recent news reports or official announcements to contradict this sentiment.
  - Prediction markets (Manifold) price for this event is low (4% to 6%).
  - Related market on Waymo rides across the Golden Gate Bridge by end of 2026 is also very low (3%).
  - No news reports or official announcements suggest Waymo plans to enter Marin County by the end of 2026.
[v4 | gemini-3.1-flash-lite] 20.7s, 8 model requests, 7 research tool calls, 2 failed, 13394 input + 392 output tokens
```

## Run it

Python 3.10 or newer.

```
git clone https://github.com/satanrayshe/odds-desk.git
cd odds-desk
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then fill in the two values
```

`.env` needs:

- `GEMINI_API_KEY`: a free key from [Google AI Studio](https://aistudio.google.com) is enough.
- `SENTRY_DSN`: from your Sentry project (Settings > Client Keys). Without it the agent still runs and nothing is sent.

Commands:

| Command | What it does |
|---|---|
| `python -m oddsdesk forecast "<question>"` | One forecast. Add `--follow-up "<message>"` (repeatable) to keep talking about the same question. |
| `python -m oddsdesk chat` | The same, interactively. |
| `python -m oddsdesk batch examples/questions.txt` | Forecast every question in a file. |
| `python -m oddsdesk report spans.jsonl` | Summarise a local span log (see below). |

Options for the first three: `--model` (default `gemini-3.1-flash-lite`), `--harness v1|v1.1|v2|v3|v4` (default `v4`), `--span-log FILE`, `--quiet`.

## How it is built

- **Model:** Gemini through the `google-genai` SDK. The default is `gemini-3.1-flash-lite`, which is on the free tier.
- **Harness:** a hand-written loop in [`oddsdesk/agent.py`](oddsdesk/agent.py). Automatic function calling is switched off, so each model request and each tool execution is a separate step.
- **Tools** ([`oddsdesk/tools.py`](oddsdesk/tools.py)), none of which needs a key:
  - `search_news`: Bing News RSS and Google News RSS
  - `search_markets`: open markets on Manifold
  - `read_page`: fetches a URL and returns its readable text
  - `submit_forecast`: records the final probability, summary and evidence

## Tracing

Setup is in [`oddsdesk/tracing.py`](oddsdesk/tracing.py).

| Span | `sentry.op` | Created by | Carries |
|---|---|---|---|
| Agent run | `gen_ai.invoke_agent` | this code | question, harness version, outcome, probability, steps, run totals |
| Model request | `gen_ai.chat` | Sentry's Google Gen AI integration | model, messages, tool definitions, input/output/cached tokens, finish reason |
| Tool call | `gen_ai.execute_tool` | this code | tool name, arguments, result, `error.type` when it failed |
| Wait before a retry | `oddsdesk.backoff` | this code | reason (`http_429`, `http_503`, `http_504`, `timeout`) and seconds |

HTTP requests made inside a tool show up as child spans of that tool call.

Each question gets one conversation ID (`sentry_sdk.ai.set_conversation_id`), so the first forecast and every follow-up turn are grouped as one conversation in Sentry, each turn being its own trace.

`--span-log FILE` appends every span to a local JSONL file from the same `before_send_span` hook that passes it on to Sentry. `python -m oddsdesk report FILE` turns that file into a per-run table: model requests, failed requests, tool calls, failed and repeated tool calls, tokens, and where the time went.

## Harness versions

The loop around the model has five versions. The older ones are kept so their traces can be reproduced and compared. Each change was made because of something a trace showed.

| Version | What changed |
|---|---|
| `v1` | First version. A tool failure is returned to the model as text; its span stays `ok`. News comes from Google News RSS. |
| `v1.1` | Same behaviour, but failures are visible: a failed tool call sets the span status to `error` with an `error.type`, and a page with under 200 characters of text counts as a failure (`empty_page`). |
| `v2` | News results come with publisher URLs (Bing first, Google headlines without their redirect links as filler). Known-unreadable URLs are refused before fetching. An identical repeated call is answered from memory. `submit_forecast` is validated and traced, so a malformed answer can be corrected. Model requests time out after 30 s and are retried. Thin search results carry a hint. |
| `v3` | A budget of 8 research calls, told to the model and counted down in every tool result. A third search that rewords two earlier ones is refused (`search_loop`). When the budget or step limit is reached, only `submit_forecast` is allowed. Pages are capped at 8,000 characters and cut to 1,500 in the history after the model has had one turn with them. |
| `v4` | `read_page` only opens a URL that a tool returned or the user gave. Anything else is refused before fetching (`invented_url`), and the model is told to copy a link or use the headline. |

### Measured on the same eight questions

One batch per version over [`examples/questions.txt`](examples/questions.txt), `gemini-3.1-flash-lite`, 25 December 2026, with a 300-second cap per question (added after the first v1 hang). The spans of every run are in [`traces/`](traces), and `python -m oddsdesk report traces/v1.jsonl` rebuilds the numbers. Each version was run once, so read this as one sample, not a benchmark; model latency in particular varies from hour to hour.

| | v1 | v1.1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| Questions answered | 7 of 8 | 6 of 8 | 7 of 8 | 8 of 8 | 8 of 8 |
| Questions that hung until stopped | 1 | 1 | 0 | 0 | 0 |
| Mean time of the runs that finished | 50.6 s | 29.0 s | 33.1 s | 37.3 s | 17.1 s |
| Model requests (failed or cut off) | 46 (2) | 53 (0) | 47 (2) | 48 (4) | 51 (1) |
| Failed tool calls, and how many showed as errors | 12, 0 shown | 11, 11 shown | 5, 5 shown | 10, 10 shown | 13, 12 shown |
| Links the model made up, and what they returned | 3, all 404 | 0 | 5, all failed | 4, all failed | 3, refused unfetched |
| Input tokens, all eight questions | 147,743 | 202,546 | 101,642 | 86,697 | 112,505 |
| Largest single request (input tokens) | 9,358 | 11,168 | 7,557 | 4,325 | 4,955 |

Notes on the table:

- In v1, 12 of 13 `read_page` calls got no article: nine Google News redirect pages with zero characters of text and three 404s. All 12 spans had status `ok`.
- The hung runs were waiting on a model request with no timeout. v1's question hung twice: the first attempt was stopped by hand after about 15 minutes and is the one in `traces/v1.jsonl`; the capped second attempt hung on its first request and left no spans. A killed run never sends its `invoke_agent` span.
- v1.1's other unanswered question ended because the model sent `submit_forecast` with the key `",probability_percent"`. v2's hit the 12-step limit.
- The three `search_loop` errors in v3 and six in v4 are searches the loop guard refused.
- The one v4 failure that was not shown was a refused search repeated word for word: the copy replayed from memory was marked `ok`. That is fixed, with a test, and the fix is newer than the v4 batch.

### Where to check each claim

| Claim | Evidence |
|---|---|
| Empty pages reported as successes in v1 | `traces/v1.jsonl`, `execute_tool read_page` spans with `"chars": 0` and status `ok` |
| A hung run looks healthy | `traces/v1.jsonl`, trace `b91fc86918094cab86c73a036694988c`: four spans, all `ok`, no `invoke_agent` |
| The model builds links from headlines | `traces/v2.jsonl` and `traces/v3.jsonl`, `read_page` spans with `http_404` |
| Made-up links are refused | `known_urls` in `oddsdesk/agent.py`, `test_v4_refuses_a_url_no_tool_returned_and_does_not_fetch_it`, `invented_url` spans in `traces/v4.jsonl` |
| The example run at the top of this page | `traces/demo.jsonl` |
| Follow-up turns form one conversation | `traces/conversation.jsonl`: three traces, one `gen_ai.conversation.id` |

Page text in `traces/` is shortened, and prompts are left out of the model spans; Sentry has both.

## Tests

```
pip install pytest
python -m pytest
```

44 tests, run on Linux by [GitHub Actions](.github/workflows/tests.yml). They use a scripted stand-in for the Gemini client and make no network calls. Tracing is tested by reading back the spans the run produced.

## Limits

- Forecasts are not checked against outcomes here. This repository measures how the agent behaves, not how well calibrated it is.
- The loop guard compares keyword overlap, so it sometimes refuses a search that was a new angle on the same subject.
- Pages behind paywalls, consent walls or bot checks cannot be read. These show up as `http_403`, `http_402` or `empty_page` errors.
- The free Gemini tier rate-limits and occasionally returns 503 or 504. The agent waits and retries, and the wait is its own span.

## License

MIT

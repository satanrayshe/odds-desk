# Odds Desk

A small forecasting research agent. You give it a yes/no question about a future event. It searches the news and prediction markets, reads pages when a headline is not enough, and answers with a probability and the evidence behind it. Every run is traced with [Sentry Agent Tracing](https://docs.sentry.io/product/agents/getting-started/): one span for the agent run, one for each model request and one for each tool call.

```
$ python -m oddsdesk forecast "Will Waymo One expand its SF Bay Area service area to Marin County by December 31, 2026?"
  step 1: model asked for search_news
    search_news('Waymo One expansion Marin County 2026') -> ok, 1307 chars
  step 2: model asked for read_page
    read_page('https://www.mercurynews.com/2026/08/17/waymo-announces-huge-expansion-') -> ok, 1433 chars
  step 3: model asked for search_news
    search_news('Waymo service Marin County "available"') -> ok, 1202 chars
  step 4: model asked for search_markets
    search_markets('Waymo Marin County 2026') -> ok, 531 chars
  step 5: model asked for search_news
    search_news('"Marin County" Waymo expansion status December 2026') -> FAILED (search_loop), 205 chars
  step 6: model asked for read_page
    read_page('https://manifold.markets/Putcallparity/will-waymo-one-expand-its-sf-ba') -> ok, 5636 chars
  step 7: model asked for submit_forecast
    submit_forecast('12') -> ok, 22 chars

Forecast: 12% YES
There is currently no evidence that Waymo has expanded to Marin County. Prediction markets reflect a low
probability, which is consistent with the lack of such an announcement and the related low probability of
Waymo crossing the Golden Gate Bridge in the same timeframe.
[v3 | gemini-3.1-flash-lite] 16.9s, 7 model requests, 6 research tool calls, 1 failed, 13645 input + 350 output tokens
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

Options for the first three: `--model` (default `gemini-3.1-flash-lite`), `--harness v1|v1.1|v2|v3` (default `v3`), `--span-log FILE`, `--quiet`.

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

The loop around the model has four versions. The older ones are kept so their traces can be reproduced and compared. Each change was made because of something a trace showed.

| Version | What changed |
|---|---|
| `v1` | First version. A tool failure is returned to the model as text; its span stays `ok`. News comes from Google News RSS. |
| `v1.1` | Same behaviour, but failures are visible: a failed tool call sets the span status to `error` with an `error.type`, and a page with under 200 characters of text counts as a failure (`empty_page`). |
| `v2` | News results come with publisher URLs (Bing first, Google headlines without their redirect links as filler). Known-unreadable URLs are refused before fetching. An identical repeated call is answered from memory. `submit_forecast` is validated and traced, so a malformed answer can be corrected. Model requests time out after 30 s and are retried. Thin search results carry a hint. |
| `v3` | A budget of 8 research calls, told to the model and counted down in every tool result. A third search that rewords two earlier ones is refused (`search_loop`). When the budget or step limit is reached, only `submit_forecast` is allowed. Pages are capped at 8,000 characters and cut to 1,500 in the history after the model has had one turn with them. |

### Measured on the same eight questions

One batch per version over [`examples/questions.txt`](examples/questions.txt), `gemini-3.1-flash-lite`, 11 December 2026. Figures come from the span logs. Each version was run once, so read them as one sample, not a benchmark; model latency in particular varies from hour to hour.

| | v1 | v2 | v3 |
|---|---|---|---|
| Questions answered | 7 of 8 | 7 of 8 | 8 of 8 |
| Mean time per question | 52.5 s | 31.1 s | 22.8 s |
| Model requests (failed) | 56 (5) | 62 (5) | 55 (2) |
| Research tool calls | 40 | 49 | 42 |
| Failed tool calls, and how many showed as errors | 7, 0 shown | 4, 4 shown | 9, 9 shown |
| Input tokens, all eight questions | 224,090 | 195,512 | 115,647 |
| Output tokens | 5,236 | 3,394 | 4,059 |
| Largest single request (input tokens) | 11,760 | 17,269 | 6,423 |

Notes on the table:

- In v1, six of the nine `read_page` calls went to Google News redirect links and came back with zero characters of text, and one got HTTP 403. All seven spans had status `ok`. The six empty pages are counted as failures here even though v1 did not report them as such.
- The unanswered v1 question ended because the model sent `submit_forecast` with the key `"1,probability_percent"`.
- The unanswered v2 question hit the 12-step limit after nine news searches that reworded the same query. That one run used 106,177 input tokens.
- Five of the nine failed tool calls in v3 are searches the loop guard refused.

## Tests

```
pip install pytest
python -m pytest
```

39 tests. They use a scripted stand-in for the Gemini client and make no network calls. Tracing is tested by reading back the spans the run produced.

## Limits

- Forecasts are not checked against outcomes here. This repository measures how the agent behaves, not how well calibrated it is.
- The loop guard compares keyword overlap, so it sometimes refuses a search that was a new angle on the same subject.
- Pages behind paywalls, consent walls or bot checks cannot be read. These show up as `http_403`, `http_402` or `empty_page` errors.
- The free Gemini tier rate-limits and occasionally returns 503 or 504. The agent waits and retries, and the wait is its own span.

## License

MIT

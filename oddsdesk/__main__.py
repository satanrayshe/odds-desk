"""Command line: forecast one question, chat about it, run a batch, or
summarise a span log."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import report, tracing
from .agent import DEFAULT_MODEL, HARNESSES, Agent, Forecast


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines from a local .env file; real environment wins."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            value = value.strip().strip('"').strip("'")
            if value:
                os.environ.setdefault(key.strip(), value)


def _printer(quiet: bool):
    def on_event(kind: str, data: dict) -> None:
        if quiet:
            return
        if kind == "tool":
            argument = next(iter(data["arguments"].values()), "")
            if data["name"] == "submit_forecast":
                argument = argument.get("probability_percent", "?")
            status = "ok" if data["ok"] else f"FAILED ({data['error']})"
            if data.get("reused"):
                status += ", reused"
            print(f"    {data['name']}({str(argument)[:70]!r}) -> {status}, {data['chars']} chars", flush=True)
        elif kind == "model":
            print(f"  step {data['step']}: model asked for {', '.join(data['calls']) or 'nothing'}", flush=True)
        elif kind == "backoff":
            print(f"    model request failed ({data['reason']}); retrying in {data['seconds']:.0f}s", flush=True)

    return on_event


def _print_forecast(forecast: Forecast) -> None:
    usage = forecast.usage
    if forecast.outcome == "reply":
        print(f"\n{forecast.reply}")
    elif forecast.probability is None:
        print(f"\nNo forecast ({forecast.outcome}).")
    else:
        print(f"\nForecast: {forecast.probability:g}% YES")
        print(forecast.summary)
        for item in forecast.key_evidence:
            print(f"  - {item}")
    research = [call for call in forecast.tool_calls if call.name != "submit_forecast"]
    failed = sum(1 for call in forecast.tool_calls if not call.ok)
    print(
        f"[{forecast.harness} | {forecast.model}] {forecast.seconds:.1f}s, {usage.model_calls} model requests, "
        f"{len(research)} research tool calls, {failed} failed, "
        f"{usage.input_tokens} input + {usage.output_tokens} output tokens"
    )


def _make_agent(args) -> Agent:
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("Set GEMINI_API_KEY (a free key from aistudio.google.com works).")
    return Agent(
        genai.Client(api_key=api_key),
        model=args.model,
        harness=HARNESSES[args.harness],
        on_event=_printer(getattr(args, "quiet", False)),
    )


def cmd_forecast(args) -> int:
    agent = _make_agent(args)
    session = agent.start(args.question)
    print(f"Question: {args.question}")
    _print_forecast(agent.run(session))
    for follow_up in args.follow_up or []:
        print(f"\nFollow-up: {follow_up}")
        _print_forecast(agent.run(session, follow_up))
    return 0


def cmd_chat(args) -> int:
    agent = _make_agent(args)
    question = input("Question: ").strip()
    session = agent.start(question)
    _print_forecast(agent.run(session))
    while True:
        try:
            message = input("\nFollow-up (empty to quit): ").strip()
        except EOFError:
            break
        if not message:
            break
        _print_forecast(agent.run(session, message))
    return 0


def cmd_batch(args) -> int:
    agent = _make_agent(args)
    with open(args.file, encoding="utf-8") as handle:
        questions = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    results = []
    for number, question in enumerate(questions, 1):
        print(f"\n[{number}/{len(questions)}] {question}")
        try:
            forecast = agent.run(agent.start(question))
        except Exception as error:  # one bad question must not stop the batch
            print(f"  run failed: {type(error).__name__}: {str(error)[:200]}")
            continue
        _print_forecast(forecast)
        results.append({"question": question, "probability": forecast.probability, "outcome": forecast.outcome})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    return 0


def cmd_report(args) -> int:
    print(report.format_report(report.summarise(report.load_spans(args.span_log))))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="oddsdesk", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_run_options(command) -> None:
        command.add_argument("--model", default=os.environ.get("ODDS_MODEL", DEFAULT_MODEL))
        command.add_argument("--harness", default=os.environ.get("ODDS_HARNESS", sorted(HARNESSES)[-1]), choices=sorted(HARNESSES))
        command.add_argument("--span-log", help="also append every span to this JSONL file")
        command.add_argument("--quiet", action="store_true")

    forecast = sub.add_parser("forecast", help="forecast one yes/no question")
    forecast.add_argument("question")
    forecast.add_argument("--follow-up", action="append", help="a follow-up message in the same conversation (repeatable)")
    add_run_options(forecast)
    forecast.set_defaults(func=cmd_forecast)

    chat = sub.add_parser("chat", help="forecast, then discuss it interactively")
    add_run_options(chat)
    chat.set_defaults(func=cmd_chat)

    batch = sub.add_parser("batch", help="forecast every question in a text file (one per line)")
    batch.add_argument("file")
    batch.add_argument("--out", help="write the forecasts to this JSON file")
    add_run_options(batch)
    batch.set_defaults(func=cmd_batch)

    rep = sub.add_parser("report", help="summarise a span log")
    rep.add_argument("span_log")
    rep.set_defaults(func=cmd_report)

    load_dotenv()
    args = parser.parse_args(argv)
    if args.command != "report":
        sending = tracing.init(span_log=args.span_log)
        print(f"Sentry: {'sending traces' if sending else 'SENTRY_DSN not set, nothing is sent'}")
    try:
        return args.func(args)
    finally:
        if args.command != "report":
            tracing.flush()


if __name__ == "__main__":
    sys.exit(main())

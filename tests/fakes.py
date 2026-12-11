"""A scripted stand-in for the Gemini client, so tests make no network calls."""
from __future__ import annotations

import copy

from google.genai import errors, types


def call(name: str, **args) -> types.Part:
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def reply(*parts: types.Part, tokens_in: int = 100, tokens_out: int = 10) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=tokens_in, candidates_token_count=tokens_out, total_token_count=tokens_in + tokens_out
        ),
    )


def text(value: str) -> types.Part:
    return types.Part(text=value)


def api_error(code: int, message: str = "") -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


class FakeModels:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list[list] = []

    def generate_content(self, *, model, contents, config):
        self.requests.append(copy.deepcopy(list(contents)))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class FakeClient:
    def __init__(self, script: list) -> None:
        self.models = FakeModels(script)

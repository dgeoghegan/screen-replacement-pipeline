"""Specification for llm/gemini.py: the client is created on first use, and failures map to our error types.

The real google.genai is never imported here: it emits a Pydantic deprecation warning on import, and these
tests do not need it.
"""
import os
import subprocess
import sys
import types

import pytest

from screen_replacement.llm import gemini


def run_python_without_api_key(code):
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)


# ---- importing is cheap (a subprocess, so imports earlier in the test session cannot hide a problem) ----

def test_importing_needs_no_api_key():
    assert run_python_without_api_key("import screen_replacement.llm.gemini").returncode == 0


def test_importing_does_not_load_the_google_library():
    result = run_python_without_api_key(
        "import sys, screen_replacement.llm.gemini; print('google.genai' in sys.modules)")
    assert result.stdout.strip() == "False"


# ---- stand-ins ----

@pytest.fixture
def fake_library(monkeypatch):
    """Stands in for google.genai, with a Client that records the keys it was created with."""
    library = types.ModuleType("google.genai")
    library.created_with = []
    library.Client = lambda api_key: library.created_with.append(api_key) or object()
    library.types = types.SimpleNamespace(
        Part=types.SimpleNamespace(from_bytes=lambda data, mime_type: ("part", data, mime_type)),
        GenerateContentConfig=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "google.genai", library)
    return library


@pytest.fixture
def fresh_client(monkeypatch):
    monkeypatch.setattr(gemini, "_client", None)


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error

    def generate_content(self, **kwargs):
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, **kwargs):
        self.models = FakeModels(**kwargs)


class FakeResponse:
    def __init__(self, text, usage="usage"):
        self.text, self.usage_metadata = text, usage


# ---- the client ----

def test_missing_key_stops_the_run_instead_of_becoming_a_gemini_error(monkeypatch, fresh_client, fake_library):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        gemini.ask_gemini_vision("prompt", b"bytes")


def test_client_is_created_once_and_reused(monkeypatch, fresh_client, fake_library):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert gemini._get_client() is gemini._get_client()
    assert fake_library.created_with == ["k"]


# ---- asking: behavior that must survive the change ----

def test_api_failure_becomes_a_gemini_api_error(monkeypatch, fake_library):
    monkeypatch.setattr(gemini, "_client", FakeClient(error=RuntimeError("down")))
    with pytest.raises(gemini.GeminiAPIError, match="down"):
        gemini.ask_gemini_vision("p", b"x")


def test_empty_response_becomes_a_gemini_parse_error(monkeypatch, fake_library):
    monkeypatch.setattr(gemini, "_client", FakeClient(response=FakeResponse("")))
    with pytest.raises(gemini.GeminiParseError):
        gemini.ask_gemini_vision("p", b"x")


def test_success_returns_the_text_and_usage(monkeypatch, fake_library):
    monkeypatch.setattr(gemini, "_client", FakeClient(response=FakeResponse('{"ok": true}')))
    assert gemini.ask_gemini_vision("p", b"x") == ('{"ok": true}', "usage")


# ---- the real library: our calls must still match its API (no network) ----

@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince212")
def test_the_real_library_accepts_the_arguments_we_pass():
    from google import genai
    from google.genai import types as real_types

    part = real_types.Part.from_bytes(data=b"x", mime_type="image/jpeg")
    config = real_types.GenerateContentConfig(response_mime_type="application/json")
    client = genai.Client(api_key="test-key-not-used")
    assert part is not None and config.response_mime_type == "application/json"
    assert callable(client.models.generate_content)


# ---- retrying transient errors (503 overloaded, 429 rate limited) -------------

class FakeAPIError(Exception):
    """Carries an HTTP status in .code, as google.genai.errors.APIError does."""

    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


class ScriptedModels:
    """Answers each call with the next item: an exception to raise, or a response to return."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ScriptedClient:
    def __init__(self, *outcomes):
        self.models = ScriptedModels(outcomes)


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(gemini.time, "sleep", recorded.append)
    return recorded


OK = FakeResponse('{"ok": true}')


def test_a_transient_error_is_retried_after_a_pause(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(FakeAPIError(503), OK)
    monkeypatch.setattr(gemini, "_client", client)
    assert gemini.ask_gemini_vision("p", b"x")[0] == '{"ok": true}'
    assert client.models.calls == 2 and sleeps == [1]


def test_the_pause_grows_with_each_retry(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(FakeAPIError(503), FakeAPIError(503), FakeAPIError(503), OK)
    monkeypatch.setattr(gemini, "_client", client)
    gemini.ask_gemini_vision("p", b"x")
    assert sleeps == [1, 2, 4]


def test_rate_limiting_is_retried_too(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(FakeAPIError(429), OK)
    monkeypatch.setattr(gemini, "_client", client)
    gemini.ask_gemini_vision("p", b"x")
    assert client.models.calls == 2


def test_it_gives_up_after_the_last_retry_and_raises_a_gemini_api_error(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(*[FakeAPIError(503) for _ in range(4)])
    monkeypatch.setattr(gemini, "_client", client)
    with pytest.raises(gemini.GeminiAPIError, match="503"):
        gemini.ask_gemini_vision("p", b"x")
    assert client.models.calls == 4 and sleeps == [1, 2, 4]


def test_other_http_errors_are_not_retried(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(FakeAPIError(400), OK)
    monkeypatch.setattr(gemini, "_client", client)
    with pytest.raises(gemini.GeminiAPIError):
        gemini.ask_gemini_vision("p", b"x")
    assert client.models.calls == 1 and sleeps == []


def test_errors_without_a_status_code_are_not_retried(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(RuntimeError("network down"), OK)
    monkeypatch.setattr(gemini, "_client", client)
    with pytest.raises(gemini.GeminiAPIError):
        gemini.ask_gemini_vision("p", b"x")
    assert client.models.calls == 1 and sleeps == []


def test_an_empty_response_is_not_retried(monkeypatch, fake_library, sleeps):
    client = ScriptedClient(FakeResponse(""), OK)
    monkeypatch.setattr(gemini, "_client", client)
    with pytest.raises(gemini.GeminiParseError):
        gemini.ask_gemini_vision("p", b"x")
    assert client.models.calls == 1


@pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince212")
def test_the_real_library_reports_the_http_status_in_code():
    from google.genai import errors

    error = errors.APIError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    assert error.code == 503

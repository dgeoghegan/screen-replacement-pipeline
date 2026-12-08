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

import os

# gemini.py raises at import without a key. Tests never call the real API (mock mode only), so a placeholder is enough.
os.environ.setdefault("GEMINI_API_KEY", "test-key-not-used")

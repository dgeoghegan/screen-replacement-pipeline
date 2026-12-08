# gemini.py
import os
import warnings
from urllib3.exceptions import NotOpenSSLWarning

GEMINI_MODEL="gemini-2.5-flash"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=NotOpenSSLWarning)

class GeminiError(Exception):
    pass

class GeminiAPIError(GeminiError):
    pass

class GeminiParseError(GeminiError):
    pass

_client = None

def _get_client():
    """Create the client on first use, so importing this module needs neither the library nor an API key."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY not set")
        from google import genai
        _client = genai.Client(api_key=api_key)
    return _client

def ask_gemini_vision(prompt: str, image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    client = _get_client()  # outside the try: a missing key stops the run instead of marking every image an error
    from google.genai import types
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
    except Exception as e:
        raise GeminiAPIError(f"API call failed: {e}") from e

    text = response.text
    if not text:
        raise GeminiParseError("Empty response from Gemini")
    return text, response.usage_metadata

# llm.py
# One place to call the LLM: plain text calls, JSON calls checked against a schema,
# and loading prompt text files. Uses the OpenAI-style /chat/completions format,
# so the provider is chosen only through .env (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY).
# It exists so retries, timeouts and JSON checking are written once, not in every module.

import json
import os
import re
import time
from pathlib import Path

import httpx
import openai
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"


class LLMError(Exception):
    """Raised when the LLM cannot give a usable answer. The message is safe to show."""


def load_env_file(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ without overwriting real variables.

    Input: path to the .env file (missing file is fine).
    Output: none. Never prints values, because they are secrets.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_prompt(name: str, **values) -> str:
    """Read prompts/<name>.txt and fill {placeholders} with values.

    Input: file name without .txt, and values for the placeholders.
    Output: the prompt text. Raises LLMError if the file does not exist.
    """
    # Only plain names are allowed, so a caller cannot read files outside prompts/.
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise LLMError(f"Invalid prompt name: {name}")
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise LLMError(f"Prompt file not found: {name}.txt")
    text = path.read_text(encoding="utf-8")
    # str.replace instead of str.format, so JSON braces inside prompts stay safe.
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def call_llm(system_prompt: str, messages: list[dict], *, temperature: float = 0.0,
             timeout: float = 30.0, retries: int = 3, backoff: float = 1.0,
             transport: httpx.BaseTransport | None = None) -> str:
    """Send a chat to the LLM and return the reply text.

    Input: system prompt, messages like [{"role": "user", "content": "..."}], and options.
        retries = total attempts. transport is only for tests (fake server).
    Output: the reply text.
    Errors: LLMError if settings are missing, the call keeps failing, or the reply is empty.
    Retries happen only for timeouts, network errors, HTTP 429 and HTTP 5xx.
    The call goes through the openai package so Future AGI tracing (traceAI) can see it.
    """
    load_env_file()
    api_key = os.environ.get("LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL")
    model = os.environ.get("LLM_MODEL")
    if not (api_key and base_url and model):
        raise LLMError("LLM is not configured. Set LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in .env.")

    full_messages = [{"role": "system", "content": system_prompt}, *messages]
    # max_retries=0: we do our own retries below so the rules are the same and visible in one place.
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0,
                           http_client=httpx.Client(transport=transport) if transport else None)
    last_problem = "unknown error"
    try:
        for attempt in range(retries):
            try:
                completion = client.chat.completions.create(
                    model=model, messages=full_messages, temperature=temperature)
            except (openai.APITimeoutError, openai.APIConnectionError):
                last_problem = "the LLM did not respond in time"
            except (openai.RateLimitError, openai.InternalServerError) as error:
                last_problem = f"the LLM service was busy (HTTP {error.status_code})"
            except openai.APIStatusError as error:
                # Other 4xx errors (bad key, bad request) will not fix themselves.
                raise LLMError(f"The LLM rejected the request (HTTP {error.status_code}).")
            except openai.OpenAIError:
                raise LLMError("The LLM sent a reply in an unexpected format.")
            else:
                return _read_reply(completion)
            if attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))
    finally:
        client.close()
    raise LLMError(f"Could not get an answer: {last_problem}. Please try again.")


def _read_reply(completion) -> str:
    """Pull the reply text out of an OpenAI-style completion, or raise LLMError."""
    try:
        text = completion.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        raise LLMError("The LLM sent a reply in an unexpected format.")
    if not isinstance(text, str) or not text.strip():
        raise LLMError("The LLM sent an empty reply.")
    return text

def _extract_json(text: str):
    """Parse JSON from a reply, tolerating ```json fences and text around the object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except ValueError:
        # Fall back to the outermost {...} block, in case the model added a sentence.
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


def call_llm_json(system_prompt: str, messages: list[dict], schema: type[BaseModel],
                  **options) -> BaseModel:
    """Call the LLM and return its answer as a validated schema object.

    Input: system prompt, messages, a pydantic model class as the schema, and call_llm options.
    Output: an instance of the schema.
    If the reply is not valid JSON for the schema, ask once more, showing the error.
    Raises LLMError if the second reply is also invalid.
    """
    conversation = list(messages)
    problem = ""
    for attempt in range(2):
        reply = call_llm(system_prompt, conversation, **options)
        try:
            return schema.model_validate(_extract_json(reply))
        except (ValueError, ValidationError) as error:
            # ValidationError is a ValueError subclass; json errors are too.
            problem = str(error)[:500]
            conversation = [
                *messages,
                {"role": "assistant", "content": reply},
                {"role": "user", "content": load_prompt("json_retry", error=problem)},
            ]
    raise LLMError("The LLM did not return valid JSON in the expected format.")

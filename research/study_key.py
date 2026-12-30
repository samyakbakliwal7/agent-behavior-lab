"""Read-only OpenRouter study-key validation. Never sends prompts or enables inference."""
from decimal import Decimal, InvalidOperation

import httpx

from agent_behavior_lab import runner
from agent_behavior_lab.llm import LLMError, offline

MAX_LIMIT = Decimal("12")


def validate(data):
    if not isinstance(data, dict) or "limit_reset" not in data or data["limit_reset"] is not None:
        raise LLMError("Study key must have a verified non-renewing limit.")
    try:
        cap = Decimal(str(data.get("limit")))
        remaining = Decimal(str(data.get("limit_remaining")))
    except InvalidOperation:
        raise LLMError("Missing or invalid spending cap or remaining balance.") from None
    if not (cap.is_finite() and remaining.is_finite() and 0 < remaining <= cap <= MAX_LIMIT):
        raise LLMError("Study key is exhausted or outside the proposed spending ceiling.")
    if data.get("include_byok_in_limit") is not True:
        raise LLMError("Study paused. OpenRouter has not confirmed that linked BYOK usage counts toward the key limit.")
    return cap, remaining


def check_key():
    if offline():
        raise LLMError("Offline mode blocks the study-key check.")
    key = runner.load_api_key("OPENROUTER_STUDY_KEY")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise LLMError("Missing or malformed OPENROUTER_STUDY_KEY.")
    if key in (runner.load_api_key("OPENROUTER_API_KEY"), runner.load_api_key("OPENROUTER_PILOT_KEY")):
        raise LLMError("Study key must be separate from the free and pilot keys.")
    try:
        response = httpx.get("https://openrouter.ai/api/v1/key", timeout=20, follow_redirects=False,
                             headers={"Authorization": "Bearer " + key})
        data = response.raise_for_status().json()["data"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise LLMError("OpenRouter key settings unavailable. No model calls made.") from None
    return validate(data)


if __name__ == "__main__":
    try:
        cap, remaining = check_key()
    except LLMError as exc:
        raise SystemExit(str(exc)) from None
    print(f"Non-renewing limit USD {cap}, remaining USD {remaining}, BYOK included. No model calls made.")

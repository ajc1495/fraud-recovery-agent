"""Which model to use, and where its API key comes from.

Keys live in environment variables. For local development they can sit in a `.env` file in the
directory you run from; `.env` is gitignored, so a key can't be committed by accident. In
production the host sets the variables instead, and no file is needed.

Switching models is a config change: `--provider` and `--model` on the command line.
"""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

from fraud_recovery.openai_compat import MAX_WAIT_S, OpenAICompatibleLLM


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_variable: str
    default_model: str
    get_key_at: str


# Groq's free tier (checked 2026-12-19), per model: 8,000 tokens a minute, 100 requests a day, and
# for the two gpt-oss models 200,000 tokens a day, which refill bit by bit. An agent call takes
# 3,000 to 5,000 tokens, so the tokens run out first. All three handled our tool calls correctly.
GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")

PROVIDERS = {
    "groq": Provider(
        base_url="https://api.groq.com/openai/v1",
        key_variable="GROQ_API_KEY",
        default_model=GROQ_MODELS[0],
        get_key_at="https://console.groq.com/keys",
    ),
}


class ConfigError(Exception):
    """The setup is incomplete, e.g. a missing key. The message says how to fix it."""


def make_llm(
    provider: str = "groq", model: str | None = None, max_wait_s: float = MAX_WAIT_S
) -> OpenAICompatibleLLM:
    if provider not in PROVIDERS:
        raise ConfigError(f"unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")
    settings = PROVIDERS[provider]
    load_dotenv(find_dotenv(usecwd=True))  # doesn't override variables that are already set
    api_key = os.environ.get(settings.key_variable, "").strip()
    if not api_key:
        raise ConfigError(
            f"{settings.key_variable} is not set. Create a key at {settings.get_key_at} and put "
            f"it in a .env file as {settings.key_variable}=..."
        )
    return OpenAICompatibleLLM(
        base_url=settings.base_url,
        api_key=api_key,
        model=model or settings.default_model,
        max_wait_s=max_wait_s,
    )

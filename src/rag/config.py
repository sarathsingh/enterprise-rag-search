"""Settings and clients. Values come from environment variables or a private .env file."""

import os
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# US dollars per million tokens: (input, output). OpenAI list prices, December 2026.
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-terra": (2.00, 12.00),
    "text-embedding-3-small": (0.02, 0.0),
}


@dataclass(frozen=True)
class Settings:
    base_url: str | None
    api_key: str
    model: str
    judge_model: str
    embedding_model: str
    qdrant_url: str


def load_settings() -> Settings:
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path.home() / ".ai-portfolio" / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return Settings(
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=api_key,
        model=os.getenv("MODEL_FAST", "gpt-6-luna"),
        judge_model=os.getenv("MODEL_STRONG", "gpt-5.6-terra"),
        embedding_model=os.getenv("MODEL_EMBEDDING", "text-embedding-3-small"),
        qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
    )


def make_client(settings: Settings):
    from openai import OpenAI

    return OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=90, max_retries=8)


class Spend:
    """Adds up token use by model, from any thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self.tokens: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def add(self, model: str, input_tokens: int, output_tokens: int = 0) -> float:
        with self._lock:
            self.tokens[model][0] += input_tokens
            self.tokens[model][1] += output_tokens
        return cost_usd(model, input_tokens, output_tokens)

    @property
    def total(self) -> float:
        return sum(cost_usd(model, *used) for model, used in self.tokens.items())


def cost_usd(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000

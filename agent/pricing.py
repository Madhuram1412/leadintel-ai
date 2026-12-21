"""OpenAI model pricing table, cost calculation, and token estimation."""

from __future__ import annotations

from typing import Dict, Tuple

# USD per 1,000,000 tokens: (input_price, output_price)
# Reference: OpenAI public API pricing (configurable / updateable as pricing evolves)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    # Groq (approximate public API rates)
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    # Gemini (approximate public API rates)
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    # Anthropic (approximate public API rates)
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    # Local Ollama
    "ollama": (0.0, 0.0),
    "llama3.2": (0.0, 0.0),
}

_TIKTOKEN_CACHE = {}


def get_model_rates(model: str) -> Tuple[float, float]:
    """Return (input_per_1m, output_per_1m) USD rates for a model name."""
    key = (model or "").strip().lower()
    if key in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[key]
    for prefix, rates in MODEL_PRICING_PER_1M.items():
        if key.startswith(prefix):
            return rates
    # Conservative default matching gpt-4o-mini
    return MODEL_PRICING_PER_1M["gpt-4o-mini"]


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculate estimated API cost in USD from token counts."""
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return 0.0
    if not model or model.lower() in {"none", "extractive_fallback", "local"}:
        return 0.0
    in_rate, out_rate = get_model_rates(model)
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 6)


def estimate_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Estimate token count using tiktoken when available, else ~4 chars/token heuristic."""
    if not text:
        return 0
    try:
        import tiktoken

        if model not in _TIKTOKEN_CACHE:
            try:
                _TIKTOKEN_CACHE[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                _TIKTOKEN_CACHE[model] = tiktoken.get_encoding("cl100k_base")
        return len(_TIKTOKEN_CACHE[model].encode(text))
    except Exception:
        # Fast offline fallback approximation
        return max(1, len(text) // 4)

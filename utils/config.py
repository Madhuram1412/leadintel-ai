"""Environment configuration loader with safe secret handling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if not val:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if not val:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


def _resolve_path(raw: str, default_rel: str) -> Path:
    path = Path(raw.strip()) if raw and raw.strip() else Path(default_rel)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def mask_api_key(key: str | None) -> str:
    """Return a safe masked preview of an API key (never exposes secret)."""
    placeholders = {
        "",
        "your_openai_api_key_here",
        "your_groq_api_key_here",
        "your_gemini_api_key_here",
        "your_anthropic_api_key_here",
        "your_tavily_api_key_here",
        "your_serpapi_api_key_here",
    }
    if not key or key.strip() in placeholders:
        return "Not configured"
    k = key.strip()
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:3]}...{k[-4:]}"


def _is_real_key(key: str | None, placeholder: str = "") -> bool:
    val = (key or "").strip()
    if not val:
        return False
    if placeholder and val == placeholder:
        return False
    return not val.startswith("your_")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    openai_api_key: str
    openai_model: str
    openai_max_retries: int
    openai_timeout_seconds: int

    crawl_use_playwright: bool
    crawl_max_pages_per_domain: int
    crawl_timeout_seconds: int
    crawl_delay_seconds: float
    crawl_respect_robots: bool
    crawl_user_agent: str

    max_content_chars_per_page: int
    max_total_llm_tokens: int

    database_path: Path
    output_json_path: Path
    output_csv_path: Path

    api_host: str
    api_port: int
    api_base_url: str

    log_level: str

    # Multi-provider LLM configuration (optional; defaults keep OpenAI behavior)
    llm_provider: str = "auto"
    openai_base_url: str = ""
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-latest"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2"

    # Optional search APIs for external founder LinkedIn enrichment
    tavily_api_key: str = ""
    serpapi_api_key: str = ""

    @property
    def has_tavily_key(self) -> bool:
        return _is_real_key(self.tavily_api_key, "your_tavily_api_key_here")

    @property
    def has_serpapi_key(self) -> bool:
        return _is_real_key(self.serpapi_api_key, "your_serpapi_api_key_here")

    @property
    def has_openai_key(self) -> bool:
        return _is_real_key(self.openai_api_key, "your_openai_api_key_here")

    @property
    def has_groq_key(self) -> bool:
        return _is_real_key(self.groq_api_key, "your_groq_api_key_here")

    @property
    def has_gemini_key(self) -> bool:
        return _is_real_key(self.gemini_api_key, "your_gemini_api_key_here")

    @property
    def has_anthropic_key(self) -> bool:
        return _is_real_key(self.anthropic_api_key, "your_anthropic_api_key_here")

    def resolve_llm_provider(self) -> str | None:
        """Resolve which LLM provider to use, or None for grounded extractive fallback."""
        requested = (self.llm_provider or "auto").strip().lower()
        if requested == "openai":
            return "openai" if self.has_openai_key else None
        if requested == "groq":
            return "groq" if self.has_groq_key else None
        if requested == "gemini":
            return "gemini" if self.has_gemini_key else None
        if requested == "anthropic":
            return "anthropic" if self.has_anthropic_key else None
        if requested == "ollama":
            return "ollama"
        if requested == "none":
            return None

        # Auto-select first configured cloud API provider
        if self.has_openai_key:
            return "openai"
        if self.has_groq_key:
            return "groq"
        if self.has_gemini_key:
            return "gemini"
        if self.has_anthropic_key:
            return "anthropic"
        return None

    @property
    def has_any_llm(self) -> bool:
        return self.resolve_llm_provider() is not None

    def public_summary(self) -> Dict[str, object]:
        """Return non-sensitive settings safe for API responses and UI display."""
        return {
            "openai_configured": self.has_openai_key,
            "openai_key_preview": mask_api_key(self.openai_api_key),
            "openai_model": self.openai_model,
            "openai_max_retries": self.openai_max_retries,
            "openai_timeout_seconds": self.openai_timeout_seconds,
            "llm_provider": self.llm_provider,
            "active_llm_provider": self.resolve_llm_provider() or "extractive_fallback",
            "groq_configured": self.has_groq_key,
            "groq_key_preview": mask_api_key(self.groq_api_key),
            "groq_model": self.groq_model,
            "gemini_configured": self.has_gemini_key,
            "gemini_key_preview": mask_api_key(self.gemini_api_key),
            "gemini_model": self.gemini_model,
            "anthropic_configured": self.has_anthropic_key,
            "anthropic_key_preview": mask_api_key(self.anthropic_api_key),
            "anthropic_model": self.anthropic_model,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "tavily_configured": self.has_tavily_key,
            "serpapi_configured": self.has_serpapi_key,
            "crawl_use_playwright": self.crawl_use_playwright,
            "crawl_max_pages_per_domain": self.crawl_max_pages_per_domain,
            "crawl_timeout_seconds": self.crawl_timeout_seconds,
            "crawl_delay_seconds": self.crawl_delay_seconds,
            "crawl_respect_robots": self.crawl_respect_robots,
            "max_content_chars_per_page": self.max_content_chars_per_page,
            "max_total_llm_tokens": self.max_total_llm_tokens,
            "database_path": str(self.database_path),
            "output_json_path": str(self.output_json_path),
            "output_csv_path": str(self.output_csv_path),
            "api_base_url": self.api_base_url,
            "log_level": self.log_level,
        }


def get_settings() -> Settings:
    """Load fresh settings from the current process environment."""
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_max_retries=max(1, _get_int("OPENAI_MAX_RETRIES", 3)),
        openai_timeout_seconds=max(10, _get_int("OPENAI_TIMEOUT_SECONDS", 60)),
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto",
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash",
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest").strip()
        or "claude-3-5-sonnet-latest",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
        or "http://localhost:11434/v1",
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2",
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        serpapi_api_key=os.getenv("SERPAPI_API_KEY", "").strip(),
        crawl_use_playwright=_get_bool("CRAWL_USE_PLAYWRIGHT", True),
        crawl_max_pages_per_domain=max(1, min(15, _get_int("CRAWL_MAX_PAGES_PER_DOMAIN", 6))),
        crawl_timeout_seconds=max(5, min(60, _get_int("CRAWL_TIMEOUT_SECONDS", 20))),
        crawl_delay_seconds=max(0.0, min(5.0, _get_float("CRAWL_DELAY_SECONDS", 0.5))),
        crawl_respect_robots=_get_bool("CRAWL_RESPECT_ROBOTS", True),
        crawl_user_agent=os.getenv(
            "CRAWL_USER_AGENT",
            "LeadIntelAI-Bot/1.0 (+https://github.com/leadintel-ai; research-agent)",
        ).strip(),
        max_content_chars_per_page=max(1000, _get_int("MAX_CONTENT_CHARS_PER_PAGE", 6000)),
        max_total_llm_tokens=max(1500, _get_int("MAX_TOTAL_LLM_TOKENS", 9000)),
        database_path=_resolve_path(os.getenv("DATABASE_PATH", ""), "outputs/leadintel.db"),
        output_json_path=_resolve_path(os.getenv("OUTPUT_JSON_PATH", ""), "outputs/output.json"),
        output_csv_path=_resolve_path(os.getenv("OUTPUT_CSV_PATH", ""), "outputs/output.csv"),
        api_host=os.getenv("API_HOST", "127.0.0.1").strip() or "127.0.0.1",
        api_port=_get_int("API_PORT", 8000),
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip()
        or "http://127.0.0.1:8000",
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


DEFAULT_TEST_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]

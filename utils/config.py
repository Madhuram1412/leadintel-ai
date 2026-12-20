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
    if not key or key.strip() in {"", "your_openai_api_key_here"}:
        return "Not configured"
    k = key.strip()
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:3]}...{k[-4:]}"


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

    @property
    def has_openai_key(self) -> bool:
        key = self.openai_api_key.strip()
        return bool(key) and key != "your_openai_api_key_here"

    def public_summary(self) -> Dict[str, object]:
        """Return non-sensitive settings safe for API responses and UI display."""
        return {
            "openai_configured": self.has_openai_key,
            "openai_key_preview": mask_api_key(self.openai_api_key),
            "openai_model": self.openai_model,
            "openai_max_retries": self.openai_max_retries,
            "openai_timeout_seconds": self.openai_timeout_seconds,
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

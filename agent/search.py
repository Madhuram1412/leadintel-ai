"""Optional search-engine integration (Tavily / SerpAPI) for founder LinkedIn enrichment.

Strictly uses official search APIs when configured via environment variables.
Never scrapes search-engine HTML or bypasses bot/CAPTCHA protections.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from agent.schemas import LeadershipMember
from utils.config import Settings
from utils.logger import get_logger

logger = get_logger("leadintel.search")

_LINKEDIN_PROFILE_RE = re.compile(
    r"^https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?$",
    re.IGNORECASE,
)


def is_valid_linkedin_profile_url(url: str | None) -> bool:
    """Return True if *url* looks like a canonical LinkedIn person profile URL."""
    if not url:
        return False
    cleaned = url.strip().split("?", 1)[0].split("#", 1)[0]
    if not _LINKEDIN_PROFILE_RE.match(cleaned):
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme in {"http", "https"} and "linkedin.com" in parsed.netloc.lower()


def _normalize_linkedin_url(url: str) -> str:
    cleaned = url.strip().split("?", 1)[0].split("#", 1)[0].rstrip("/")
    if cleaned.startswith("http://"):
        cleaned = "https://" + cleaned[len("http://") :]
    return cleaned


def _name_matches_result(person_name: str, title: str, url: str) -> bool:
    """Lightweight check that the search result actually refers to *person_name*."""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{2,}", person_name)]
    if not tokens:
        return False
    haystack = f"{title} {url}".lower()
    # Require at least first and last name tokens (or the single token if 1 word)
    if len(tokens) == 1:
        return tokens[0] in haystack
    return tokens[0] in haystack and tokens[-1] in haystack


class LinkedInSearchEnricher:
    """Enriches leadership members missing LinkedIn URLs via Tavily or SerpAPI."""

    def __init__(self, settings: Settings, timeout_seconds: float = 10.0) -> None:
        self.settings = settings
        self.timeout_seconds = timeout_seconds

    @property
    def active_provider(self) -> Optional[str]:
        if self.settings.has_tavily_key:
            return "tavily"
        if self.settings.has_serpapi_key:
            return "serpapi"
        return None

    def enrich_leadership(
        self,
        company_name: str,
        domain: str,
        leadership: List[LeadershipMember],
        max_lookups: int = 5,
    ) -> Tuple[List[LeadershipMember], List[str], List[str]]:
        """Attempt to fill missing ``linkedin_url`` fields using an official search API.

        Returns:
            ``(updated_leadership, discovered_urls, warnings)``
        """
        provider = self.active_provider
        if not provider or not leadership:
            return leadership, [], []

        missing = [m for m in leadership if not m.linkedin_url][:max_lookups]
        if not missing:
            return leadership, [], []

        discovered: List[str] = []
        warnings: List[str] = []
        label = (company_name or domain).strip()

        for member in missing:
            query = f'site:linkedin.com/in "{member.name}" "{label}"'
            try:
                if provider == "tavily":
                    url = self._search_tavily(query, member.name)
                else:
                    url = self._search_serpapi(query, member.name)
                if url:
                    member.linkedin_url = url
                    discovered.append(url)
                    logger.info(
                        "[%s] Found LinkedIn via %s for %s: %s",
                        domain,
                        provider,
                        member.name,
                        url,
                    )
            except Exception as exc:
                msg = f"LinkedIn search lookup ({provider}) failed for {member.name}: {exc}"
                logger.warning("[%s] %s", domain, msg)
                warnings.append(msg)

        return leadership, discovered, warnings

    def _search_tavily(self, query: str, person_name: str) -> Optional[str]:
        payload = {
            "api_key": self.settings.tavily_api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": 3,
            "include_domains": ["linkedin.com"],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()

        for item in data.get("results", []):
            url = str(item.get("url") or "")
            title = str(item.get("title") or "")
            if is_valid_linkedin_profile_url(url) and _name_matches_result(person_name, title, url):
                return _normalize_linkedin_url(url)
        return None

    def _search_serpapi(self, query: str, person_name: str) -> Optional[str]:
        params = {
            "engine": "google",
            "q": query,
            "num": 3,
            "api_key": self.settings.serpapi_api_key,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get("https://serpapi.com/search.json", params=params)
            resp.raise_for_status()
            data = resp.json()

        for item in data.get("organic_results", []):
            url = str(item.get("link") or "")
            title = str(item.get("title") or "")
            if is_valid_linkedin_profile_url(url) and _name_matches_result(person_name, title, url):
                return _normalize_linkedin_url(url)
        return None

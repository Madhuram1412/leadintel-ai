"""robots.txt etiquette checker with caching."""

from __future__ import annotations

from typing import Dict, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from utils.logger import get_logger

logger = get_logger("leadintel.robots")


class RobotsChecker:
    """Fetches, caches, and evaluates robots.txt policies per origin."""

    def __init__(self, user_agent: str, timeout: float = 6.0, enabled: bool = True) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.enabled = enabled
        self._cache: Dict[str, Optional[RobotFileParser]] = {}
        self._status: Dict[str, str] = {}

    def _get_parser(self, origin: str) -> Optional[RobotFileParser]:
        if origin in self._cache:
            return self._cache[origin]

        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)

        try:
            with httpx.Client(
                timeout=self.timeout,
                follow_redirects=True,
                headers={"User-Agent": self.user_agent},
            ) as client:
                resp = client.get(robots_url)
            if resp.status_code == 200 and resp.text:
                # Guard against HTML error pages returned with 200
                ctype = resp.headers.get("content-type", "").lower()
                if "text/html" in ctype and "<html" in resp.text[:300].lower():
                    self._cache[origin] = None
                    self._status[origin] = "no_valid_robots"
                    return None
                parser.parse(resp.text.splitlines())
                self._cache[origin] = parser
                self._status[origin] = "parsed"
                return parser
            if resp.status_code in {401, 403}:
                # Conservative: note restriction without blocking entire origin unless explicit Disallow
                self._cache[origin] = None
                self._status[origin] = f"http_{resp.status_code}"
                return None
            self._cache[origin] = None
            self._status[origin] = f"http_{resp.status_code}"
            return None
        except Exception as exc:
            logger.debug("robots.txt fetch skipped for %s: %s", robots_url, exc)
            self._cache[origin] = None
            self._status[origin] = "unreachable"
            return None

    def is_allowed(self, url: str) -> bool:
        """Return True if crawling `url` is allowed by robots.txt (or check disabled)."""
        if not self.enabled:
            return True
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False
        origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        parser = self._get_parser(origin)
        if parser is None:
            return True
        try:
            allowed_specific = parser.can_fetch(self.user_agent, url)
            allowed_star = parser.can_fetch("*", url)
            # Standard robots.txt precedence: respect specific rule if available, else wildcard
            return allowed_specific if allowed_specific is not None else allowed_star
        except Exception:
            return True

    def get_origin_status(self, url: str) -> str:
        """Return cached robots.txt status string for reporting."""
        parsed = urlparse(url)
        origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        return self._status.get(origin, "not_checked")

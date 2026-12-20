"""Autonomous web crawler using Playwright (with httpx fallback) and strict safety guards."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set, Tuple
from urllib.parse import urljoin

import httpx

from agent.cleaner import clean_html_to_page, discover_internal_links
from agent.schemas import CrawlPage
from utils.config import Settings, get_settings
from utils.logger import get_logger
from utils.robots import RobotsChecker
from utils.validators import normalize_url, validate_url_for_crawl

logger = get_logger("leadintel.crawler")

# Signatures indicating WAF / anti-bot challenge pages (we detect and stop cleanly; never bypass)
_BOT_BLOCK_PATTERNS = (
    re.compile(r"cf-browser-verification|cf-challenge-running|challenges\.cloudflare\.com", re.I),
    re.compile(r"attention required!\s*\|\s*cloudflare", re.I),
    re.compile(r"just a moment\.\.\.", re.I),
    re.compile(r"verify you are human|are you a robot|human verification", re.I),
    re.compile(r"access denied.*reference #|perimeterx|datadome|px-captcha|hcaptcha", re.I),
)

# Common high-signal fallback paths tried only if homepage discovery finds fewer than target
_FALLBACK_PATHS = [
    ("/about", "about"),
    ("/company", "company"),
    ("/team", "team"),
    ("/leadership", "leadership"),
    ("/pricing", "pricing"),
    ("/contact", "contact"),
]


@dataclass
class DomainCrawlResult:
    """Aggregated outcome of crawling a single company domain."""

    domain: str
    canonical_url: str
    pages: List[CrawlPage] = field(default_factory=list)
    discovered_urls: List[str] = field(default_factory=list)
    robots_status: str = "not_checked"
    bot_blocked: bool = False
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    render_engine_used: str = "none"


def detect_bot_blocking(html: str, http_status: int) -> bool:
    """Detect common anti-bot challenge pages or hard WAF blocks."""
    sample = (html or "")[:12000]
    if http_status in {403, 429, 503}:
        if len(sample) < 12000:
            if any(pat.search(sample) for pat in _BOT_BLOCK_PATTERNS):
                return True
        if http_status == 403 and ("access denied" in sample.lower() or "forbidden" in sample.lower()):
            return True
    # Cloudflare/Turnstile interstitial returned with 200/503
    if len(sample) < 25000 and sum(1 for pat in _BOT_BLOCK_PATTERNS if pat.search(sample)) >= 1:
        # Avoid false positives on normal pages that merely mention security words
        if "<title>just a moment" in sample.lower() or "cf-challenge" in sample.lower() or "verify you are human" in sample.lower():
            return True
    return False


class AutonomousCrawler:
    """Crawls company websites autonomously with page discovery, dedup, retries, and SSRF protection."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        use_playwright: Optional[bool] = None,
        max_pages: Optional[int] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.use_playwright = (
            self.settings.crawl_use_playwright if use_playwright is None else use_playwright
        )
        self.max_pages = max_pages or self.settings.crawl_max_pages_per_domain
        self.timeout_s = self.settings.crawl_timeout_seconds
        self.delay_s = self.settings.crawl_delay_seconds
        self.user_agent = self.settings.crawl_user_agent
        self.progress_callback = progress_callback
        self.robots = RobotsChecker(
            user_agent=self.user_agent,
            timeout=6.0,
            enabled=self.settings.crawl_respect_robots,
        )

    def _emit(self, message: str) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(message)
            except Exception:
                pass
        else:
            logger.info(message)

    def _fetch_with_httpx(self, url: str, allowed_domain: str) -> Tuple[str, int, str, Optional[str]]:
        """Fetch HTML via httpx with retry & redirect SSRF validation."""
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        last_err: Optional[str] = None
        for attempt in range(2):
            try:
                with httpx.Client(
                    timeout=self.timeout_s,
                    follow_redirects=True,
                    max_redirects=5,
                    headers=headers,
                ) as client:
                    resp = client.get(url)
                final_url = str(resp.url)
                if not validate_url_for_crawl(final_url, allowed_domain, verify_dns=False):
                    return "", resp.status_code, final_url, f"Redirect outside allowed domain blocked: {final_url}"
                ctype = resp.headers.get("content-type", "").lower()
                if "text/html" not in ctype and "application/xhtml" not in ctype:
                    return "", resp.status_code, final_url, f"Skipped non-HTML content type: {ctype}"
                return resp.text, resp.status_code, final_url, None
            except httpx.TimeoutException:
                last_err = f"Timeout after {self.timeout_s}s"
            except httpx.ConnectError as exc:
                last_err = f"Connection error: {exc}"
            except Exception as exc:
                last_err = f"HTTP error: {exc}"
            if attempt == 0:
                time.sleep(0.8)
        return "", 0, url, last_err

    def _launch_playwright_browser(self, playwright_obj):
        """Try bundled Chromium first, then installed Chrome, then installed Edge."""
        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-dev-shm-usage",
        ]
        attempts = [
            ("chromium", {"headless": True, "args": launch_args}),
            ("chrome", {"headless": True, "channel": "chrome", "args": launch_args}),
            ("msedge", {"headless": True, "channel": "msedge", "args": launch_args}),
        ]
        last_error: Optional[Exception] = None
        for label, kwargs in attempts:
            try:
                browser = playwright_obj.chromium.launch(**kwargs)
                return browser, f"playwright:{label}"
            except Exception as exc:
                last_error = exc
                logger.debug("Playwright launch failed for %s: %s", label, exc)
        raise RuntimeError(f"Could not launch any Playwright browser: {last_error}")

    def _fetch_page_playwright(
        self,
        context,
        url: str,
        allowed_domain: str,
        engine_label: str,
    ) -> Tuple[str, int, str, Optional[str]]:
        """Render a single page in Playwright, aborting heavy media assets."""
        page = context.new_page()
        page.set_default_timeout(self.timeout_s * 1000)

        def _route_filter(route):
            req_type = route.request.resource_type
            if req_type in {"image", "media", "font", "stylesheet"}:
                route.abort()
            else:
                route.continue_()

        try:
            page.route("**/*", _route_filter)
            resp = page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_s * 1000)
            # Brief settle for client-rendered SPAs (React/Next/Vue)
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
            page.wait_for_timeout(450)
            final_url = page.url or url
            status = resp.status if resp else 200
            if not validate_url_for_crawl(final_url, allowed_domain, verify_dns=False):
                return "", status, final_url, f"Redirect outside allowed domain blocked: {final_url}"
            html = page.content()
            return html, status, final_url, None
        except Exception as exc:
            return "", 0, url, str(exc)
        finally:
            try:
                page.close()
            except Exception:
                pass

    def crawl_domain(self, domain: str, canonical_url: str) -> DomainCrawlResult:
        """Autonomously discover and crawl relevant pages for a single company domain."""
        result = DomainCrawlResult(domain=domain, canonical_url=canonical_url)
        visited: Set[str] = set()
        queue: List[Tuple[str, str]] = [(canonical_url, "home")]

        self._emit(f"[{domain}] Checking robots.txt and initializing crawler...")
        if not self.robots.is_allowed(canonical_url):
            result.robots_status = "disallowed_root"
            result.warnings.append(f"robots.txt disallows crawling {canonical_url}; respecting restriction.")
            result.error_message = "Crawling disallowed by robots.txt"
            return result
        result.robots_status = self.robots.get_origin_status(canonical_url)

        pw_manager = None
        browser = None
        context = None
        engine_label = "httpx"

        if self.use_playwright:
            try:
                from playwright.sync_api import sync_playwright

                pw_manager = sync_playwright().start()
                browser, engine_label = self._launch_playwright_browser(pw_manager)
                context = browser.new_context(
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    viewport={"width": 1366, "height": 768},
                    java_script_enabled=True,
                )
                self._emit(f"[{domain}] Browser automation active ({engine_label}).")
            except Exception as exc:
                msg = f"Playwright unavailable ({exc}); falling back to httpx."
                logger.warning("[%s] %s", domain, msg)
                result.warnings.append(msg)
                context = None
                engine_label = "httpx_fallback"

        result.render_engine_used = engine_label

        try:
            idx = 0
            root_home_processed = False
            while idx < len(queue) and len(result.pages) < self.max_pages:
                target_url, page_type = queue[idx]
                is_root_home = (idx == 0 and page_type == "home")
                idx += 1

                norm_url = normalize_url(target_url)
                if norm_url in visited:
                    continue
                if not validate_url_for_crawl(target_url, domain, verify_dns=False):
                    continue
                if self.settings.crawl_respect_robots and not self.robots.is_allowed(target_url):
                    result.warnings.append(f"Skipped disallowed by robots.txt: {target_url}")
                    continue

                visited.add(norm_url)
                if len(result.pages) > 0 and self.delay_s > 0:
                    time.sleep(self.delay_s)

                self._emit(f"[{domain}] Crawling ({len(result.pages) + 1}/{self.max_pages}) {page_type}: {target_url}")

                used_engine = engine_label
                if context is not None:
                    html, status, final_url, err = self._fetch_page_playwright(
                        context, target_url, domain, engine_label
                    )
                    # Retry once with httpx if Playwright hits a transient navigation error
                    if err and not html:
                        logger.debug("[%s] Playwright failed on %s (%s); trying httpx.", domain, target_url, err)
                        html, status, final_url, err = self._fetch_with_httpx(target_url, domain)
                        used_engine = "httpx_fallback"
                else:
                    html, status, final_url, err = self._fetch_with_httpx(target_url, domain)

                visited.add(normalize_url(final_url))

                if err and not html:
                    if is_root_home:
                        result.warnings.append(f"Homepage fetch error: {err}")
                        result.error_message = err
                    else:
                        result.warnings.append(f"Skipped {target_url}: {err}")
                    continue

                if status == 404 or status >= 500:
                    if is_root_home and status >= 400:
                        result.error_message = f"HTTP {status} returned by {target_url}"
                    else:
                        result.warnings.append(f"HTTP {status} on {target_url} (skipped).")
                    continue

                if detect_bot_blocking(html, status):
                    result.warnings.append(f"Bot protection/challenge detected on {target_url} (HTTP {status}).")
                    if is_root_home:
                        result.bot_blocked = True
                        result.error_message = f"Bot-blocking challenge detected (HTTP {status})."
                        blocked_page = CrawlPage(
                            url=final_url,
                            page_type=page_type,
                            http_status=status,
                            render_engine=used_engine,
                            bot_blocked=True,
                            error="Bot protection detected",
                        )
                        result.pages.append(blocked_page)
                        break
                    continue

                if not html or len(html.strip()) < 100:
                    result.warnings.append(f"Empty or minimal HTML at {target_url}.")
                    continue

                cleaned_page = clean_html_to_page(
                    url=final_url,
                    raw_html=html,
                    page_type=page_type,
                    http_status=status,
                    render_engine=used_engine,
                    max_chars=self.settings.max_content_chars_per_page,
                )

                if cleaned_page.clean_char_count < 80 and not is_root_home:
                    continue

                result.pages.append(cleaned_page)

                # Discover internal pages from root homepage ONLY
                if is_root_home and not root_home_processed:
                    root_home_processed = True
                    discovered = discover_internal_links(
                        html=html,
                        base_url=final_url,
                        allowed_domain=domain,
                        max_candidates=max(12, self.max_pages * 3),
                    )
                    for d_url, d_type, _score in discovered:
                        d_norm = normalize_url(d_url)
                        if d_norm not in visited and d_norm not in {normalize_url(q[0]) for q in queue}:
                            queue.append((d_url, d_type))
                            result.discovered_urls.append(d_url)

                    # Add conservative fallback paths if discovery found fewer than max_pages
                    existing_types = {q[1] for q in queue}
                    for path, f_type in _FALLBACK_PATHS:
                        if f_type in existing_types:
                            continue
                        candidate = urljoin(final_url, path)
                        c_norm = normalize_url(candidate)
                        if c_norm not in visited and c_norm not in {normalize_url(q[0]) for q in queue}:
                            queue.append((candidate, f_type))
                            result.discovered_urls.append(candidate)

            result.robots_status = self.robots.get_origin_status(canonical_url)
            if not result.pages and not result.error_message:
                result.error_message = "No readable HTML pages could be extracted."
        finally:
            if context is not None:
                try:
                    context.close()
                except Exception:
                    pass
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass
            if pw_manager is not None:
                try:
                    pw_manager.stop()
                except Exception:
                    pass

        return result

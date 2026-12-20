"""Intelligent HTML cleaning, Markdown conversion, entity pre-extraction, and token optimization."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Comment, Tag

from agent.pricing import estimate_tokens
from agent.schemas import CrawlPage
from utils.validators import normalize_url, validate_url_for_crawl

# Email regex (conservative to avoid capturing filenames or JS expressions)
_EMAIL_RE = re.compile(
    r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,12})\b"
)

_IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "email.com",
    "yourdomain.com",
    "company.com",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "w3.org",
    "schema.org",
    "gravatar.com",
    "cloudflare.com",
    "placeholder.com",
    "test.com",
}

_IGNORED_EMAIL_LOCAL_PREFIXES = (
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "mailer-daemon",
    "postmaster",
    "bounce",
    "example",
    "user",
    "name",
    "firstname",
    "lastname",
    "john.doe",
    "jane.doe",
    "your",
)

_IGNORED_EMAIL_TLDS = {
    "png", "jpg", "jpeg", "gif", "svg", "webp", "ico", "css", "js",
    "woff", "woff2", "ttf", "map", "json", "xml", "mp4", "webm", "pdf",
}

_LINKEDIN_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:company|in|school)/[A-Za-z0-9._%\-]+/?",
    re.IGNORECASE,
)

# Priority keywords for page classification (URL path matched first; avoid substring traps like 'api-lifecycle-management')
PAGE_TYPE_URL_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("leadership", ("/leadership", "/executives", "/founders", "/management-team", "/board", "/exec-team")),
    ("team", ("/team", "/our-team", "/people", "/who-we-are", "/meet-the-team")),
    ("about", ("/about", "/about-us", "/our-story", "/mission", "/history")),
    ("company", ("/company", "/corporate", "/overview", "/who-we-are")),
    ("pricing", ("/pricing", "/plans", "/enterprise", "/subscriptions")),
    ("contact", ("/contact", "/contact-us", "/get-in-touch", "/sales", "/talk-to-sales", "/reach-us")),
    ("products", ("/product", "/products", "/platform", "/features", "/solutions", "/use-cases")),
]

PAGE_TYPE_ANCHOR_PATTERNS: List[Tuple[str, Tuple[str, ...]]] = [
    ("leadership", ("leadership", "executives", "our founders", "leadership team")),
    ("team", ("our team", "meet the team", "team")),
    ("about", ("about us", "about", "our story", "our mission")),
    ("company", ("company", "who we are")),
    ("pricing", ("pricing", "plans")),
    ("contact", ("contact us", "contact sales", "contact", "get in touch", "talk to sales")),
    ("products", ("products", "platform", "features")),
]

# Non-primary subdomains to skip during business intelligence discovery
_SKIP_SUBDOMAINS = (
    "blog.", "docs.", "documentation.", "academy.", "learn.", "community.",
    "forum.", "discuss.", "discord.", "slack.", "status.", "security.",
    "trust.", "help.", "support.", "app.", "dashboard.", "portal.",
    "console.", "api.", "cdn.", "static.", "assets.", "media.", "press.",
    "news.", "events.", "careers.", "jobs.", "shop.", "store.", "mail.",
    "login.", "auth.", "signin.", "signup.", "sandbox.", "playground.",
)

# Skip non-content or noisy links during page discovery
_SKIP_PATH_KEYWORDS = (
    "/blog", "/docs", "/documentation", "/changelog", "/legal", "/privacy",
    "/terms", "/cookies", "/security", "/status", "/login", "/signin", "/sign-in",
    "/signup", "/sign-up", "/register", "/auth", "/dashboard", "/app/", "/api/",
    "/download", "/assets/", "/static/", "/media/", "/rss", "/feed", "/sitemap",
    "/wp-json", "/cdn-cgi", ".pdf", ".zip", ".png", ".jpg", ".svg", ".xml", ".json",
    "/community", "/forum", "/events", "/webinars", "/press", "/news", "/jobs",
    "/careers", "/academy", "/discord", "/slack", "/tutorials", "/templates",
)

# Tags whose entire subtree should be removed before text extraction
_REMOVE_TAGS = (
    "script", "style", "svg", "noscript", "iframe", "canvas",
    "video", "audio", "picture", "source", "object", "embed", "template",
)

# Noise class/id indicators (cookie banners, modals, popups)
_NOISE_ATTR_RE = re.compile(
    r"(cookie[-_]?banner|cookie[-_]?consent|gdpr|onetrust|cybot|modal[-_]?backdrop|sr-only|visually-hidden)",
    re.IGNORECASE,
)

# Page type priority order when trimming total tokens for the LLM
PAGE_PRIORITY = {
    "home": 0,
    "about": 1,
    "leadership": 2,
    "team": 3,
    "company": 4,
    "pricing": 5,
    "products": 6,
    "contact": 7,
    "other": 8,
}


def is_valid_public_email(email: str) -> bool:
    """Filter out junk/placeholder/asset strings masquerading as email addresses."""
    if not email or "@" not in email:
        return False
    cleaned = email.strip().lower().strip(".,;:!?\"'()[]<>")
    if len(cleaned) > 100 or ".." in cleaned:
        return False
    parts = cleaned.split("@")
    if len(parts) != 2:
        return False
    local, domain = parts
    if not local or not domain or "." not in domain:
        return False
    if any(local.startswith(p) for p in _IGNORED_EMAIL_LOCAL_PREFIXES):
        return False
    if domain in _IGNORED_EMAIL_DOMAINS:
        return False
    tld = domain.rsplit(".", 1)[-1]
    if tld in _IGNORED_EMAIL_TLDS or len(tld) < 2:
        return False
    if re.search(r"[0-9a-f]{24,}", local):  # likely hash/sentry token
        return False
    return True


def normalize_linkedin_url(url: str) -> str | None:
    """Normalize a public LinkedIn company/profile URL."""
    if not url:
        return None
    cleaned = url.strip().split("?")[0].split("#")[0].rstrip("/")
    match = _LINKEDIN_RE.search(cleaned)
    if not match:
        return None
    found = match.group(0).rstrip("/")
    # Reject generic share/feed/login links
    lowered = found.lower()
    if any(bad in lowered for bad in ("/share", "/sharing", "/login", "/signup", "/pub/dir", "/jobs/")):
        return None
    return found


def extract_json_ld(soup: BeautifulSoup) -> List[Dict[str, Any]]:
    """Parse JSON-LD structured data blocks before stripping <script> tags."""
    objects: List[Dict[str, Any]] = []
    for tag in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = tag.string or tag.get_text()
        if not raw or not raw.strip():
            continue
        try:
            data = json.loads(raw.strip())
        except Exception:
            continue
        if isinstance(data, dict):
            if "@graph" in data and isinstance(data["@graph"], list):
                objects.extend(item for item in data["@graph"] if isinstance(item, dict))
            else:
                objects.append(data)
        elif isinstance(data, list):
            objects.extend(item for item in data if isinstance(item, dict))
    return objects


def extract_meta_info(soup: BeautifulSoup) -> Dict[str, str]:
    """Extract useful title, site name, and meta description fields."""
    info: Dict[str, str] = {}
    if soup.title and soup.title.string:
        info["title"] = " ".join(soup.title.string.split()).strip()

    for attr, key in (
        ({"property": "og:site_name"}, "site_name"),
        ({"property": "og:title"}, "og_title"),
        ({"name": "application-name"}, "application_name"),
        ({"name": "description"}, "description"),
        ({"property": "og:description"}, "og_description"),
        ({"name": "twitter:description"}, "twitter_description"),
    ):
        tag = soup.find("meta", attrs=attr)
        if tag and tag.get("content"):
            val = " ".join(str(tag["content"]).split()).strip()
            if val:
                info[key] = val
    return info


def extract_emails_from_soup(soup: BeautifulSoup, raw_html: str = "") -> List[str]:
    """Extract deduplicated public business email addresses from mailto links & visible text."""
    found: List[str] = []
    seen: Set[str] = set()

    def _add(candidate: str) -> None:
        cleaned = candidate.strip().lower().strip(".,;:!?\"'()[]<>")
        if cleaned.startswith("mailto:"):
            cleaned = cleaned[7:].split("?")[0].strip()
        if is_valid_public_email(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    for a in soup.find_all("a", href=True):
        href = str(a["href"])
        if href.lower().startswith("mailto:"):
            _add(href)

    # Scan visible text only (avoid capturing JS bundles)
    text_blob = soup.get_text(" ", strip=True)
    for match in _EMAIL_RE.findall(text_blob):
        _add(match)

    # Also check JSON-LD email fields inside raw_html
    if raw_html:
        for match in re.findall(r'"email"\s*:\s*"([^"]+)"', raw_html, re.IGNORECASE):
            _add(match)

    return found


def extract_linkedin_from_soup(soup: BeautifulSoup, json_ld: List[Dict[str, Any]]) -> List[str]:
    """Extract real public LinkedIn URLs from anchor tags and JSON-LD sameAs."""
    found: List[str] = []
    seen: Set[str] = set()

    def _add(raw_url: str) -> None:
        norm = normalize_linkedin_url(raw_url)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            found.append(norm)

    for a in soup.find_all("a", href=True):
        href = str(a["href"])
        if "linkedin.com/" in href.lower():
            _add(href)

    for obj in json_ld:
        same_as = obj.get("sameAs")
        if isinstance(same_as, str) and "linkedin.com/" in same_as.lower():
            _add(same_as)
        elif isinstance(same_as, list):
            for entry in same_as:
                if isinstance(entry, str) and "linkedin.com/" in entry.lower():
                    _add(entry)

    # Sort so company pages appear before individual profiles
    found.sort(key=lambda u: (0 if "/company/" in u.lower() else 1, u.lower()))
    return found


def classify_page_type(url: str, anchor_text: str = "", allowed_domain: str = "") -> str:
    """Classify a discovered URL into one of the target intelligence page types."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = (parsed.path or "/").lower().rstrip("/")
    if path in {"", "/"}:
        # Only treat the root domain itself as 'home', never subdomains like docs. or blog.
        if allowed_domain and host != allowed_domain.lower().removeprefix("www."):
            return "other"
        return "home"
    for page_type, keywords in PAGE_TYPE_URL_PATTERNS:
        if any(kw in path for kw in keywords):
            return page_type
    anchor = " ".join((anchor_text or "").lower().split())
    if anchor and len(anchor) <= 32:
        for page_type, phrases in PAGE_TYPE_ANCHOR_PATTERNS:
            if any(anchor == p or anchor.startswith(p + " ") for p in phrases):
                return page_type
    return "other"


def discover_internal_links(
    html: str,
    base_url: str,
    allowed_domain: str,
    max_candidates: int = 20,
) -> List[Tuple[str, str, int]]:
    """Discover and score relevant internal pages (About, Team, Leadership, Contact, Company, Pricing).

    Returns list of (normalized_url, page_type, priority_score) sorted best-first.
    """
    soup = BeautifulSoup(html, "lxml")
    candidates: Dict[str, Tuple[str, int]] = {}
    base_norm = normalize_url(base_url)
    root_domain = allowed_domain.lower().removeprefix("www.").rstrip(".")

    for a in soup.find_all("a", href=True):
        href = str(a.get("href", "")).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = urljoin(base_url, href)
        if not validate_url_for_crawl(absolute, allowed_domain):
            continue

        norm = normalize_url(absolute)
        if norm == base_norm:
            continue

        parsed = urlparse(norm)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        # Skip non-marketing subdomains (docs, blog, status, security, discord, academy, etc.)
        if host != root_domain:
            if any(host.startswith(sub) for sub in _SKIP_SUBDOMAINS):
                continue
            # Strongly restrict discovery to primary company domain
            continue

        path_lower = (parsed.path or "/").lower()
        # Keep only shallow paths (avoid deep blog/doc trees)
        depth = len([seg for seg in path_lower.split("/") if seg])
        if depth > 3:
            continue
        if any(skip in path_lower for skip in _SKIP_PATH_KEYWORDS):
            continue

        anchor = " ".join(a.get_text(" ", strip=True).split())[:80]
        page_type = classify_page_type(norm, anchor, allowed_domain=root_domain)
        if page_type in {"other", "home"}:
            continue

        # Score: prefer exact short paths matching target categories
        score = 100 - PAGE_PRIORITY.get(page_type, 8) * 10 - depth * 5
        if depth == 1:
            score += 15
        if path_lower.rstrip("/") in {
            "/about", "/about-us", "/pricing", "/contact", "/contact-us",
            "/team", "/leadership", "/company", "/company/about",
        }:
            score += 20

        existing = candidates.get(norm)
        if existing is None or score > existing[1]:
            candidates[norm] = (page_type, score)

    ordered = sorted(
        ((url, ptype, score) for url, (ptype, score) in candidates.items()),
        key=lambda item: (-item[2], item[0]),
    )
    # Keep diversity: max 2 URLs per page_type before taking more
    selected: List[Tuple[str, str, int]] = []
    type_counts: Dict[str, int] = {}
    for item in ordered:
        ptype = item[1]
        if type_counts.get(ptype, 0) >= 2:
            continue
        selected.append(item)
        type_counts[ptype] = type_counts.get(ptype, 0) + 1
        if len(selected) >= max_candidates:
            break
    return selected


def _soup_to_markdown(root: Tag) -> str:
    """Convert cleaned BeautifulSoup DOM into compact, LLM-friendly Markdown."""
    lines: List[str] = []
    seen_lines: Set[str] = set()

    def _emit(line: str) -> None:
        normalized = " ".join(line.split()).strip()
        if not normalized or len(normalized) < 2:
            return
        # Deduplicate exact repetitive short lines (e.g., repeated CTAs)
        dedup_key = normalized.lower()
        if dedup_key in seen_lines and len(normalized) < 120:
            return
        seen_lines.add(dedup_key)
        lines.append(normalized)

    for el in root.descendants:
        if not isinstance(el, Tag):
            continue
        # Skip nested content inside already handled headings/list items/table rows
        if el.name in {"h1", "h2", "h3", "h4"}:
            txt = el.get_text(" ", strip=True)
            if txt:
                level = int(el.name[1])
                _emit(f"{'#' * level} {txt}")
        elif el.name == "p":
            txt = el.get_text(" ", strip=True)
            if txt and len(txt) >= 12:
                _emit(txt)
        elif el.name == "li":
            # Avoid nested duplicate parent <li>
            if el.find(["p", "li"]):
                continue
            txt = el.get_text(" ", strip=True)
            if txt and len(txt) >= 4:
                _emit(f"- {txt}")
        elif el.name == "tr":
            cells = [
                " ".join(td.get_text(" ", strip=True).split())
                for td in el.find_all(["th", "td"], recursive=False)
            ]
            cells = [c for c in cells if c]
            if cells:
                _emit(" | ".join(cells))
        elif el.name == "blockquote":
            txt = el.get_text(" ", strip=True)
            if txt and len(txt) >= 15:
                _emit(f"> {txt}")

    markdown = "\n".join(lines)
    # Fallback for heavily div-based SPAs with few semantic <p>/<li> tags
    if len(markdown) < 180:
        fallback_lines: List[str] = []
        seen_fb: Set[str] = set()
        for raw in root.get_text("\n", strip=True).splitlines():
            clean = " ".join(raw.split()).strip()
            if len(clean) < 4:
                continue
            if clean.lower() in seen_fb:
                continue
            seen_fb.add(clean.lower())
            fallback_lines.append(clean)
        markdown = "\n".join(fallback_lines)

    return re.sub(r"\n{3,}", "\n\n", markdown).strip()


def clean_html_to_page(
    url: str,
    raw_html: str,
    page_type: str = "home",
    http_status: int = 200,
    render_engine: str = "playwright",
    max_chars: int = 6000,
) -> CrawlPage:
    """Clean raw HTML, extract metadata/emails/LinkedIn/JSON-LD, and convert to compact Markdown."""
    raw_char_count = len(raw_html or "")
    soup = BeautifulSoup(raw_html or "", "lxml")

    # Step 1: Extract structured data & entities BEFORE removing scripts/nav/footer
    json_ld = extract_json_ld(soup)
    meta = extract_meta_info(soup)
    emails = extract_emails_from_soup(soup, raw_html=raw_html or "")
    linkedin_urls = extract_linkedin_from_soup(soup, json_ld=json_ld)

    # Step 2: Strip comments and non-content elements
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag_name in _REMOVE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove cookie banners / hidden elements
    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        aria_hidden = str(tag.get("aria-hidden", "")).lower()
        style = str(tag.get("style", "")).lower()
        cls_id = " ".join(
            [
                " ".join(tag.get("class", [])) if isinstance(tag.get("class"), list) else str(tag.get("class", "")),
                str(tag.get("id", "")),
            ]
        )
        if aria_hidden == "true" or "display:none" in style.replace(" ", ""):
            tag.decompose()
            continue
        if tag.name in {"div", "section", "aside"} and _NOISE_ATTR_RE.search(cls_id):
            tag.decompose()

    # Step 3: Remove pure navigation chrome (copy first for safe fallback)
    body = soup.body if soup.body else soup
    body_text_full = _soup_to_markdown(body)

    main_container = body.find("main") or body.find(attrs={"role": "main"})
    if main_container:
        cleaned_md = _soup_to_markdown(main_container)
        # If <main> misses important footer/team content or is tiny, enrich with nav-stripped body
        if len(cleaned_md) < 300:
            for chrome_tag in body.find_all(["nav", "header"]):
                chrome_tag.decompose()
            cleaned_md = _soup_to_markdown(body)
    else:
        for chrome_tag in body.find_all(["nav"]):
            chrome_tag.decompose()
        cleaned_md = _soup_to_markdown(body)

    if len(cleaned_md) < 120 and len(body_text_full) > len(cleaned_md):
        cleaned_md = body_text_full

    # Prepend compact title + meta description for strong factual grounding
    title = meta.get("title") or meta.get("og_title") or meta.get("site_name") or ""
    meta_desc = meta.get("description") or meta.get("og_description") or meta.get("twitter_description") or ""
    header_parts: List[str] = []
    if title:
        header_parts.append(f"PAGE TITLE: {title}")
    if meta_desc:
        header_parts.append(f"META DESCRIPTION: {meta_desc}")
    if header_parts:
        cleaned_md = "\n".join(header_parts) + ("\n\n" + cleaned_md if cleaned_md else "")

    if len(cleaned_md) > max_chars:
        cleaned_md = cleaned_md[:max_chars].rsplit("\n", 1)[0].strip()

    tokens_est = estimate_tokens(cleaned_md)

    return CrawlPage(
        url=url,
        page_type=page_type,
        title=title,
        meta_description=meta_desc,
        clean_markdown=cleaned_md,
        raw_char_count=raw_char_count,
        clean_char_count=len(cleaned_md),
        tokens_estimate=tokens_est,
        extracted_emails=emails,
        extracted_linkedin_urls=linkedin_urls,
        json_ld_objects=json_ld[:6],
        http_status=http_status,
        render_engine=render_engine,
    )


def build_llm_context_bundle(
    pages: List[CrawlPage],
    max_total_tokens: int = 9000,
) -> Tuple[str, int, int]:
    """Assemble token-optimized multi-page Markdown bundle with preserved source URLs.

    Returns: (context_markdown, raw_tokens_before_cleaning, tokens_after_cleaning)
    """
    raw_chars = sum(p.raw_char_count for p in pages)
    raw_tokens_est = max(0, raw_chars // 4)

    ordered = sorted(
        [p for p in pages if p.clean_markdown.strip() and not p.bot_blocked],
        key=lambda p: (PAGE_PRIORITY.get(p.page_type, 8), p.url),
    )

    sections: List[str] = []
    used_tokens = 0
    seen_lines: Set[str] = set()

    for page in ordered:
        # Remove lines duplicated verbatim across earlier pages (shared footer/banner text)
        unique_lines: List[str] = []
        for line in page.clean_markdown.splitlines():
            key = line.strip().lower()
            if not key:
                continue
            if len(key) >= 25 and key in seen_lines:
                continue
            seen_lines.add(key)
            unique_lines.append(line.strip())

        page_body = "\n".join(unique_lines)
        if not page_body:
            continue

        block = (
            f"=== SOURCE PAGE ({page.page_type.upper()}) ===\n"
            f"URL: {page.url}\n"
            f"{page_body}\n"
        )
        block_tokens = estimate_tokens(block)

        remaining = max_total_tokens - used_tokens
        if remaining <= 200:
            break
        if block_tokens > remaining:
            # Trim proportionally to fit remaining token budget
            allowed_chars = max(400, remaining * 3)
            block = block[:allowed_chars].rsplit("\n", 1)[0] + "\n...[truncated for token budget]\n"
            block_tokens = estimate_tokens(block)

        sections.append(block)
        used_tokens += block_tokens

    # Include compact verified contact & social section at the end
    all_emails = sorted({e for p in pages for e in p.extracted_emails})
    all_linkedin = sorted({u for p in pages for u in p.extracted_linkedin_urls})
    if all_emails or all_linkedin:
        contact_lines = ["=== PRE-EXTRACTED LINKS & CONTACTS FROM HTML ==="]
        if all_emails:
            contact_lines.append("Public emails found: " + ", ".join(all_emails[:15]))
        if all_linkedin:
            contact_lines.append("LinkedIn URLs found: " + ", ".join(all_linkedin[:15]))
        sections.append("\n".join(contact_lines))

    bundle = "\n\n".join(sections).strip()
    final_tokens = estimate_tokens(bundle)
    return bundle, raw_tokens_est, final_tokens

"""Standalone Company Intelligence Pipeline (LeadIntel AI).

Single-file autonomous pipeline that takes target company domains, crawls their
public web presence with Playwright (falling back to httpx), strips boilerplate
into token-optimized text, and extracts strict Pydantic-validated intelligence
using an LLM (OpenAI, Groq, Gemini, Anthropic, or Ollama) with a grounded
extractive fallback when no API key is configured.

Usage:
    python standalone_pipeline.py
    python standalone_pipeline.py postman.com supabase.com vapi.ai --max-pages 5
    python standalone_pipeline.py --provider ollama --model llama3.2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]

RELEVANT_PATH_KEYWORDS = (
    "/about",
    "/team",
    "/leadership",
    "/company",
    "/contact",
    "/pricing",
)

CANDIDATE_SUBPATHS = [
    "/about",
    "/company",
    "/team",
    "/leadership",
    "/contact",
    "/contact-us",
    "/pricing",
]

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
LINKEDIN_RE = re.compile(
    r"https?://(?:www\.)?linkedin\.com/(?:company|in)/[A-Za-z0-9\-_%]+",
    re.IGNORECASE,
)
BOT_BLOCK_MARKERS = (
    "just a moment...",
    "attention required! | cloudflare",
    "verify you are human",
    "enable javascript and cookies to continue",
    "access denied",
    "captcha",
)
IGNORED_EMAIL_DOMAINS = ("example.com", "sentry.io", "wixpress.com", "schema.org")
IGNORED_EMAIL_EXTS = (".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif", ".css", ".js")

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


# ---------------------------------------------------------------------------
# Pydantic Output Schemas (Strict Structured Outputs)
# ---------------------------------------------------------------------------


class TeamMember(BaseModel):
    """Publicly listed leadership or team member."""

    name: str = Field(..., description="Full name as listed on the website.")
    role: str = Field(default="Not specified", description="Role or job title.")
    linkedin_url: Optional[str] = Field(
        default=None, description="Public LinkedIn profile URL if discoverable."
    )


class CompanyIntel(BaseModel):
    """Structured intelligence extracted for a single company domain."""

    domain: str
    status: str = Field(default="success", description="success | partial | blocked | failed")
    extraction_mode: str = Field(default="extractive_fallback")
    company_overview: Optional[str] = Field(
        default=None,
        description="A concise 2-sentence summary of what the company does.",
    )
    target_audience_icp: Optional[str] = Field(
        default=None,
        description="Who their product is built for (e.g., Developers building backend applications).",
    )
    contact_points: List[str] = Field(
        default_factory=list,
        description="Generic or public emails explicitly found on the site.",
    )
    key_leadership: List[TeamMember] = Field(
        default_factory=list,
        description="Names, roles/titles, and LinkedIn profile URLs found on the site.",
    )
    data_confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Estimated score between 0.0 and 1.0 indicating quality/completeness.",
    )
    pages_crawled: List[str] = Field(default_factory=list)
    raw_chars: int = 0
    clean_chars: int = 0
    warnings: List[str] = Field(default_factory=list)


class LLMExtractPayload(BaseModel):
    """Strict schema passed to the LLM for structured extraction."""

    company_overview: Optional[str] = Field(
        default=None,
        description="Exactly 2 concise, factual sentences summarizing what the company does.",
    )
    target_audience_icp: Optional[str] = Field(
        default=None,
        description="Concise description of the target audience / ICP.",
    )
    contact_points: List[str] = Field(
        default_factory=list,
        description="ONLY public emails explicitly present in the provided text.",
    )
    key_leadership: List[TeamMember] = Field(
        default_factory=list,
        description="ONLY real leadership/team members explicitly named in the provided text.",
    )


# ---------------------------------------------------------------------------
# Helpers: Text Cleaning, Token Optimization & Sentence Limiting
# ---------------------------------------------------------------------------


def limit_to_two_sentences(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return None
    parts = re.split(
        r"(?<!\bInc)(?<!\bCo)(?<!\bLtd)(?<!\bCorp)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\be\.g)(?<!\bi\.e)(?<!\bU\.S)(?<=[.!?])\s+(?=[A-Z0-9\"'])",
        cleaned,
    )
    kept = [p.strip() for p in parts if p.strip()][:2]
    result = " ".join(kept)
    if result and result[-1] not in ".!?":
        result += "."
    return result or None


def is_valid_email(email: str) -> bool:
    low = email.strip().lower()
    if "@" not in low or len(low) > 100:
        return False
    if low.endswith(IGNORED_EMAIL_EXTS):
        return False
    domain = low.split("@", 1)[1]
    return not any(domain == bad or domain.endswith(f".{bad}") for bad in IGNORED_EMAIL_DOMAINS)


def clean_html(html: str, url: str, max_chars: int = 4500) -> Dict[str, Any]:
    """Extract clean text, emails, LinkedIn URLs, and meta description from raw HTML."""
    soup = BeautifulSoup(html, "lxml")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if meta_tag and meta_tag.get("content"):
        meta_desc = " ".join(str(meta_tag["content"]).split()).strip()

    # Pre-extract emails & LinkedIn URLs before stripping nav/footer/scripts
    emails: Set[str] = set()
    linkedin_urls: Set[str] = set()
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if href.lower().startswith("mailto:"):
            addr = href[7:].split("?", 1)[0].strip().lower()
            if is_valid_email(addr):
                emails.add(addr)
        for match in LINKEDIN_RE.findall(href):
            linkedin_urls.add(match.rstrip("/"))

    raw_text_scan = soup.get_text(" ", strip=True)
    for match in EMAIL_RE.findall(raw_text_scan):
        if is_valid_email(match):
            emails.add(match.lower())

    # Discover internal subpages
    parsed_base = urlparse(url)
    base_host = parsed_base.netloc.lower().removeprefix("www.")
    discovered: List[str] = []
    seen_links: Set[str] = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(url, str(a["href"]).strip())
        p = urlparse(href)
        if p.scheme not in {"http", "https"}:
            continue
        host = p.netloc.lower().removeprefix("www.")
        if host != base_host:
            continue
        path_low = p.path.lower()
        if any(kw in path_low for kw in RELEVANT_PATH_KEYWORDS):
            norm = f"{p.scheme}://{p.netloc}{p.path}".rstrip("/")
            if norm not in seen_links and norm != url.rstrip("/"):
                seen_links.add(norm)
                discovered.append(norm)

    # Strip boilerplate elements to optimize LLM tokens
    for tag in soup(["script", "style", "svg", "noscript", "iframe", "canvas", "header", "nav", "footer", "aside"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines: List[str] = []
    for elem in root.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = " ".join(elem.get_text(" ", strip=True).split())
        if len(txt) < 3:
            continue
        prefix = f"## " if elem.name in {"h1", "h2", "h3"} else "- " if elem.name == "li" else ""
        lines.append(f"{prefix}{txt}")

    clean_text = "\n".join(lines)[:max_chars]
    return {
        "url": url,
        "title": title,
        "meta_description": meta_desc,
        "clean_text": clean_text,
        "raw_chars": len(html),
        "clean_chars": len(clean_text),
        "emails": sorted(emails),
        "linkedin_urls": sorted(linkedin_urls),
        "discovered_links": discovered,
    }


def is_bot_blocked(html: str, status_code: int) -> bool:
    if status_code in {403, 429, 503}:
        low = html[:6000].lower()
        return any(marker in low for marker in BOT_BLOCK_MARKERS) or status_code == 429
    low = html[:6000].lower()
    return any(marker in low for marker in BOT_BLOCK_MARKERS)


# ---------------------------------------------------------------------------
# Step 1: Automated Browsing (Playwright with httpx fallback)
# ---------------------------------------------------------------------------


def fetch_page(url: str, page_obj: Any = None, timeout_ms: int = 18000) -> Tuple[int, str, Optional[str]]:
    """Fetch a single URL using Playwright when available, otherwise httpx."""
    if page_obj is not None:
        try:
            resp = page_obj.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page_obj.wait_for_timeout(1200)
            status = int(resp.status) if resp else 0
            return status, page_obj.content(), None
        except Exception as exc:
            return 0, "", f"Playwright error on {url}: {exc}"

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_ms / 1000.0) as client:
            resp = client.get(url, headers={"User-Agent": "LeadIntelAI-Standalone/1.0"})
            return int(resp.status_code), resp.text, None
    except Exception as exc:
        return 0, "", f"HTTP error on {url}: {exc}"


def crawl_domain(domain: str, max_pages: int = 5, use_playwright: bool = True) -> Tuple[List[Dict[str, Any]], List[str], bool]:
    """Crawl homepage + relevant subpages for one domain safely."""
    clean_dom = domain.strip().lower().removeprefix("https://").removeprefix("http://").split("/")[0]
    home_url = f"https://{clean_dom}"
    pages: List[Dict[str, Any]] = []
    warnings: List[str] = []
    bot_blocked = False

    pw_ctx = None
    browser = None
    page_obj = None

    if use_playwright:
        try:
            from playwright.sync_api import sync_playwright

            pw_ctx = sync_playwright().start()
            for channel in (None, "chrome", "msedge"):
                try:
                    kwargs = {"headless": True}
                    if channel:
                        kwargs["channel"] = channel
                    browser = pw_ctx.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser:
                context = browser.new_context(
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    )
                )
                page_obj = context.new_page()
                page_obj.route(
                    "**/*",
                    lambda route: route.abort()
                    if route.request.resource_type in {"image", "media", "font"}
                    else route.continue_(),
                )
        except Exception as exc:
            warnings.append(f"Playwright unavailable ({exc}); falling back to httpx.")

    try:
        status, html, err = fetch_page(home_url, page_obj)
        if err:
            warnings.append(err)
        if status == 0 and page_obj is not None:
            # Retry once with httpx if browser failed
            status, html, err = fetch_page(home_url, None)
            if err:
                warnings.append(err)

        if not html:
            return pages, warnings, bot_blocked

        if is_bot_blocked(html, status):
            warnings.append(f"Bot protection detected on {home_url} (HTTP {status}).")
            return pages, warnings, True

        if status >= 400:
            warnings.append(f"HTTP {status} on {home_url}.")
            return pages, warnings, False

        home_parsed = clean_html(html, home_url)
        pages.append(home_parsed)

        # Build queue: discovered links + fallback standard subpaths
        queue: List[str] = list(home_parsed["discovered_links"])
        for subpath in CANDIDATE_SUBPATHS:
            cand = urljoin(home_url, subpath).rstrip("/")
            if cand not in queue and cand != home_url.rstrip("/"):
                queue.append(cand)

        for target_url in queue:
            if len(pages) >= max_pages:
                break
            st, sub_html, sub_err = fetch_page(target_url, page_obj)
            if sub_err:
                warnings.append(sub_err)
                continue
            if st == 404:
                warnings.append(f"HTTP 404 on {target_url} (skipped).")
                continue
            if st >= 400 or not sub_html:
                warnings.append(f"HTTP {st} on {target_url} (skipped).")
                continue
            if is_bot_blocked(sub_html, st):
                warnings.append(f"Bot block on {target_url} (skipped).")
                continue
            pages.append(clean_html(sub_html, target_url))
    finally:
        if browser:
            try:
                browser.close()
            except Exception:
                pass
        if pw_ctx:
            try:
                pw_ctx.stop()
            except Exception:
                pass

    return pages, warnings, bot_blocked


# ---------------------------------------------------------------------------
# Step 3: LLM Extraction (with Grounded Fallback)
# ---------------------------------------------------------------------------


def resolve_provider(cli_provider: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (provider, api_key) for extraction."""
    req = (cli_provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    env_map = {
        "openai": os.getenv("OPENAI_API_KEY", "").strip(),
        "groq": os.getenv("GROQ_API_KEY", "").strip(),
        "gemini": os.getenv("GEMINI_API_KEY", "").strip(),
        "anthropic": os.getenv("ANTHROPIC_API_KEY", "").strip(),
    }

    def _valid(key: str) -> bool:
        return bool(key) and not key.startswith("your_")

    if req == "ollama":
        return "ollama", "ollama"
    if req in env_map:
        return (req, env_map[req]) if _valid(env_map[req]) else (None, None)
    if req == "none":
        return None, None
    for name in ("openai", "groq", "gemini", "anthropic"):
        if _valid(env_map[name]):
            return name, env_map[name]
    return None, None


def extract_with_llm(
    domain: str,
    context_text: str,
    provider: str,
    api_key: str,
    model_override: Optional[str] = None,
) -> LLMExtractPayload:
    system_prompt = (
        "Extract factual B2B company intelligence STRICTLY from the provided website text. "
        "Never invent emails, people, or LinkedIn URLs. "
        "Keep company_overview strictly to 2 concise sentences summarizing what the company does."
    )
    user_prompt = f"Domain: {domain}\n\n{context_text}"

    if provider == "anthropic":
        import anthropic

        model = model_override or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=1200,
            system=system_prompt,
            tools=[
                {
                    "name": "save_intel",
                    "description": "Save structured company intelligence.",
                    "input_schema": LLMExtractPayload.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": "save_intel"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        block = next(b for b in resp.content if getattr(b, "type", "") == "tool_use")
        return LLMExtractPayload.model_validate(block.input)

    from openai import OpenAI

    default_models = {
        "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        "ollama": os.getenv("OLLAMA_MODEL", "llama3.2"),
    }
    model = model_override or default_models[provider]
    base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        if provider == "ollama"
        else PROVIDER_BASE_URLS.get(provider)
    )
    kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)

    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=LLMExtractPayload,
            temperature=0.1,
        )
        if resp.choices[0].message.parsed:
            return resp.choices[0].message.parsed
    except Exception:
        pass

    schema = json.dumps(LLMExtractPayload.model_json_schema())
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": f"{system_prompt}\nRespond ONLY with JSON matching:\n{schema}"},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    return LLMExtractPayload.model_validate_json(resp.choices[0].message.content or "{}")


def extract_fallback(pages: List[Dict[str, Any]]) -> LLMExtractPayload:
    """Strictly grounded fallback when no LLM API key is configured."""
    overview_parts: List[str] = []
    for p in pages:
        if p["meta_description"] and p["meta_description"] not in overview_parts:
            overview_parts.append(p["meta_description"])
        if len(overview_parts) >= 2:
            break
    overview = limit_to_two_sentences(" ".join(overview_parts))

    combined_low = " ".join(p["clean_text"] for p in pages).lower()
    audience_hints = []
    if "developer" in combined_low or "api" in combined_low:
        audience_hints.append("Developers & engineering teams")
    if "voice" in combined_low and "agent" in combined_low:
        audience_hints.append("teams building conversational voice AI agents")
    if "enterprise" in combined_low:
        audience_hints.append("enterprise organizations")
    icp = f"Built for {', '.join(audience_hints)}." if audience_hints else None

    emails = sorted({e for p in pages for e in p["emails"]})
    return LLMExtractPayload(
        company_overview=overview,
        target_audience_icp=icp,
        contact_points=emails,
        key_leadership=[],
    )


def score_confidence(intel: LLMExtractPayload, pages_count: int, used_llm: bool, blocked: bool) -> float:
    if pages_count == 0:
        return 0.0
    score = 0.0
    score += 0.25 * min(1.0, pages_count / 4.0)
    score += 0.25 if intel.company_overview else 0.0
    score += 0.15 if intel.target_audience_icp else 0.0
    score += 0.15 if intel.contact_points else 0.0
    score += 0.10 if intel.key_leadership else 0.0
    score += 0.10 if used_llm else 0.05
    if blocked:
        score = min(score, 0.35)
    return round(min(1.0, score), 3)


def analyze_domains(
    domains: List[str],
    max_pages: int = 5,
    use_playwright: bool = True,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> List[CompanyIntel]:
    """Run the full autonomous pipeline over a list of company domains."""
    resolved_provider, api_key = resolve_provider(provider)
    results: List[CompanyIntel] = []

    for domain in domains:
        try:
            pages, warnings, blocked = crawl_domain(domain, max_pages=max_pages, use_playwright=use_playwright)
            if not pages:
                results.append(
                    CompanyIntel(
                        domain=domain,
                        status="blocked" if blocked else "failed",
                        extraction_mode="none",
                        warnings=warnings,
                    )
                )
                continue

            raw_chars = sum(p["raw_chars"] for p in pages)
            clean_chars = sum(p["clean_chars"] for p in pages)
            context_bundle = "\n\n".join(
                f"=== PAGE: {p['url']} ===\nTITLE: {p['title']}\nMETA: {p['meta_description']}\n{p['clean_text']}"
                for p in pages
            )[:16000]

            used_llm = False
            mode = "extractive_fallback"
            if resolved_provider and api_key:
                try:
                    extracted = extract_with_llm(domain, context_bundle, resolved_provider, api_key, model)
                    extracted.company_overview = limit_to_two_sentences(extracted.company_overview)
                    # Ground contact_points to actually crawled emails
                    crawled_emails = {e.lower() for p in pages for e in p["emails"]}
                    extracted.contact_points = sorted(
                        {e.lower() for e in extracted.contact_points if e.lower() in crawled_emails}
                        | crawled_emails
                    )
                    used_llm = True
                    mode = f"{resolved_provider}_llm"
                except Exception as exc:
                    warnings.append(f"{resolved_provider} LLM failed ({exc}); used grounded fallback.")
                    extracted = extract_fallback(pages)
            else:
                warnings.append("No LLM API key configured; ran grounded extractive fallback.")
                extracted = extract_fallback(pages)

            confidence = score_confidence(extracted, len(pages), used_llm, blocked)
            results.append(
                CompanyIntel(
                    domain=domain,
                    status="partial" if warnings and not extracted.company_overview else "success",
                    extraction_mode=mode,
                    company_overview=extracted.company_overview,
                    target_audience_icp=extracted.target_audience_icp,
                    contact_points=extracted.contact_points,
                    key_leadership=extracted.key_leadership,
                    data_confidence_score=confidence,
                    pages_crawled=[p["url"] for p in pages],
                    raw_chars=raw_chars,
                    clean_chars=clean_chars,
                    warnings=warnings,
                )
            )
        except Exception as exc:
            results.append(
                CompanyIntel(
                    domain=domain,
                    status="failed",
                    extraction_mode="none",
                    warnings=[f"Unhandled error: {exc}"],
                )
            )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone Company Intelligence Pipeline")
    parser.add_argument("domains", nargs="*", default=DEFAULT_DOMAINS, help="Target company domains")
    parser.add_argument("--max-pages", type=int, default=5, help="Max pages per domain")
    parser.add_argument("--no-playwright", action="store_true", help="Use httpx only")
    parser.add_argument("--provider", type=str, default=None, help="openai | groq | gemini | anthropic | ollama | none")
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name")
    parser.add_argument("--output", type=Path, default=Path("outputs/standalone_output.json"))
    args = parser.parse_args()

    results = analyze_domains(
        domains=args.domains,
        max_pages=args.max_pages,
        use_playwright=not args.no_playwright,
        provider=args.provider,
        model=args.model,
    )
    payload = [r.model_dump() for r in results]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved standalone output to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

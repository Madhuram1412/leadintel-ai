"""AI-powered structured extraction (OpenAI LLM) with grounded extractive fallback."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.cleaner import is_valid_public_email, normalize_linkedin_url
from agent.pricing import estimate_cost_usd
from agent.schemas import CrawlPage, LeadershipMember, LLMCompanyExtraction, TokenUsage
from utils.config import Settings, get_settings
from utils.logger import get_logger

logger = get_logger("leadintel.extractor")

SYSTEM_PROMPT = """You are LeadIntel AI, a rigorous B2B Company Intelligence analyst.
Your job is to extract structured company intelligence STRICTLY from the provided crawled website pages.

CRITICAL ANTI-HALLUCINATION RULES:
1. Only extract facts explicitly supported by the provided website text and pre-extracted links.
2. NEVER invent, guess, or recall from prior training knowledge:
   - email addresses (only include emails literally present in the text/pre-extracted list)
   - leadership names or titles (only include people explicitly named in the text)
   - LinkedIn URLs (only include URLs literally present in the text/pre-extracted list)
3. If any field cannot be verified from the crawled content, set it to null (or empty list []) and add the field name to `data_gaps`.
4. Keep `company_overview` strictly to 2 concise, factual sentences summarizing what the company does.
5. Keep `products_and_services` and `target_audience` concise and non-redundant (up to 8 items each).
6. For `ideal_customer_profile`, summarize who benefits most strictly based on product, pricing, and audience evidence found on the site (do not invent employee counts or revenue unless stated).
7. Every leadership member should include their `source_url` from the exact page where their name appeared.
"""

# Conservative industry keyword rules for grounded extractive fallback
_INDUSTRY_SIGNALS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Voice AI & Conversational AI Infrastructure", ("voice ai", "voice agent", "voice agents", "conversational ai", "telephony")),
    ("API Development & Developer Tools", ("api platform", "api development", "apis", "api client", "postman")),
    ("Developer Infrastructure & Cloud Database (BaaS)", ("postgres database", "backend as a service", "postgres", "supabase", "open source firebase")),
    ("Cybersecurity & Identity", ("cybersecurity", "zero trust", "threat detection", "identity management", "siem")),
    ("Fintech & Payments Infrastructure", ("payment processing", "fintech", "billing platform", "financial infrastructure", "banking api")),
    ("Data & AI Analytics", ("data warehouse", "business intelligence", "data pipeline", "machine learning platform", "llm observability")),
    ("Developer Tools & Cloud Infrastructure", ("developer platform", "cloud infrastructure", "devops", "observability", "sdk")),
    ("B2B SaaS / Enterprise Software", ("saas", "workflow automation", "crm", "enterprise software", "platform for teams")),
]

# Explicit audience signals for grounded extractive fallback
_AUDIENCE_SIGNALS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Developers & Software Engineers", ("developers", "software engineers", "engineering teams", "devs")),
    ("AI & Voice Engineers", ("voice ai", "ai engineers", "ai agents", "llm")),
    ("Startups & Fast-Growing Teams", ("startups", "founders", "indie", "small teams", "ship fast")),
    ("Enterprise Organizations", ("enterprise", "fortune 500", "large organizations", "soc 2", "hipaa", "sso")),
    ("Product & Engineering Leaders", ("product teams", "ctos", "vp of engineering", "engineering leaders")),
    ("QA & API Testing Teams", ("api testing", "qa teams", "testers", "quality assurance")),
    ("Data & Backend Teams", ("backend", "postgres", "data teams", "database")),
]

# Role regex for grounded fallback extraction of real leadership listed in JSON-LD / team pages
_ROLE_TITLE_RE = re.compile(
    r"\b(Co-?Founder(?:\s*(?:&|and)\s*(?:CEO|CTO|COO|CPO))?|Chief Executive Officer|CEO|"
    r"Chief Technology Officer|CTO|Chief Operating Officer|COO|Chief Product Officer|CPO|"
    r"Chief Revenue Officer|CRO|Chief Financial Officer|CFO|Chief Marketing Officer|CMO|"
    r"President|Founder|VP of [A-Za-z ]{2,25}|Vice President of [A-Za-z ]{2,25}|"
    r"Head of [A-Za-z ]{2,25})\b"
)

_PERSON_NAME_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z.\-']+){1,2}$")
_BAD_NAME_WORDS = {
    "api", "ai", "cloud", "data", "enterprise", "team", "company", "platform",
    "product", "pricing", "contact", "about", "privacy", "security", "terms",
    "support", "sales", "learn", "more", "read", "get", "started", "build",
    "sign", "free", "plan", "home", "blog", "docs", "voice", "agent", "agents",
    "developer", "developers", "postgres", "database", "open", "source",
    # Prevent job titles / VC firms from being mistaken for leadership names
    "senior", "junior", "staff", "principal", "lead", "accountant", "engineer",
    "designer", "manager", "director", "analyst", "assistant", "executive",
    "recruiter", "specialist", "architect", "capital", "ventures", "partners",
    "fund", "labs", "holdings", "group", "solutions", "systems", "technologies",
}


def _dedup_preserve_order(items: List[str], limit: int = 12) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        clean = " ".join(str(item or "").split()).strip(" -•|")
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean)
            if len(out) >= limit:
                break
    return out


def _limit_to_two_sentences(text: Optional[str]) -> Optional[str]:
    """Ensure company_overview is strictly at most 2 concise sentences."""
    if not text:
        return None
    cleaned = " ".join(str(text).split()).strip()
    if not cleaned:
        return None
    # Split on sentence-ending punctuation followed by whitespace and a capital/quote/digit
    # Avoid splitting on common abbreviations like Inc., Co., e.g., i.e., U.S., Mr., Dr.
    sentences = re.split(
        r"(?<!\bInc)(?<!\bCo)(?<!\bLtd)(?<!\bCorp)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\be\.g)(?<!\bi\.e)(?<!\bU\.S)(?<=[.!?])\s+(?=[A-Z0-9\"'])",
        cleaned,
    )
    kept = [s.strip() for s in sentences if s.strip()][:2]
    if not kept:
        return None
    result = " ".join(kept)
    if result and result[-1] not in ".!?":
        result += "."
    return result


def _verify_grounding(
    parsed: LLMCompanyExtraction,
    pages: List[CrawlPage],
    context_text: str,
) -> LLMCompanyExtraction:
    """Post-verify LLM-returned emails, LinkedIn URLs, and leadership against actual crawled data."""
    lower_context = context_text.lower()
    html_emails = {e.lower() for p in pages for e in p.extracted_emails}
    html_linkedin = {u.lower(): u for p in pages for u in p.extracted_linkedin_urls}

    # Verify emails actually exist in HTML or context
    verified_emails: List[str] = []
    seen_e: Set[str] = set()
    for email in list(parsed.public_emails) + sorted(html_emails):
        clean = str(email).strip().lower()
        if not is_valid_public_email(clean) or clean in seen_e:
            continue
        if clean in html_emails or clean in lower_context:
            seen_e.add(clean)
            verified_emails.append(clean)

    # Verify LinkedIn URLs actually exist in HTML or context
    verified_linkedin: List[str] = []
    seen_li: Set[str] = set()
    for url in list(parsed.linkedin_urls) + list(html_linkedin.values()):
        norm = normalize_linkedin_url(str(url))
        if not norm:
            continue
        key = norm.lower()
        if key in seen_li:
            continue
        if key in html_linkedin or key in lower_context:
            seen_li.add(key)
            verified_linkedin.append(norm)

    # Verify leadership names actually appear in crawled content
    verified_leadership: List[LeadershipMember] = []
    seen_names: Set[str] = set()
    for member in parsed.leadership:
        name_clean = member.name.strip()
        if len(name_clean) < 4:
            continue
        if name_clean.lower() not in lower_context:
            logger.debug("Dropped ungrounded leadership entry not found in context: %s", name_clean)
            continue
        if name_clean.lower() in seen_names:
            continue
        li_url = member.linkedin_url
        if li_url and li_url.lower() not in html_linkedin and li_url.lower() not in lower_context:
            li_url = None
        seen_names.add(name_clean.lower())
        verified_leadership.append(
            LeadershipMember(
                name=name_clean,
                title=member.title,
                linkedin_url=li_url,
                source_url=member.source_url,
            )
        )

    # Compute honest data gaps
    gaps = list(parsed.data_gaps)
    if not parsed.company_name and "company_name" not in gaps:
        gaps.append("company_name")
    if not verified_emails and "public_emails" not in gaps:
        gaps.append("public_emails (not publicly listed on crawled pages)")
    if not verified_leadership and "leadership" not in gaps:
        gaps.append("leadership (not publicly listed on crawled pages)")
    if not verified_linkedin and "linkedin_urls" not in gaps:
        gaps.append("linkedin_urls (not found on crawled pages)")

    return parsed.model_copy(
        update={
            "company_overview": _limit_to_two_sentences(parsed.company_overview),
            "public_emails": verified_emails,
            "linkedin_urls": verified_linkedin,
            "leadership": verified_leadership,
            "data_gaps": _dedup_preserve_order(gaps, limit=12),
        }
    )


def _extract_company_name_fallback(domain: str, pages: List[CrawlPage]) -> Optional[str]:
    """Derive official company name strictly from JSON-LD, og:site_name, or <title>."""
    for p in pages:
        for obj in p.json_ld_objects:
            if str(obj.get("@type", "")).lower() in {"organization", "corporation", "softwareapplication", "website"}:
                name = str(obj.get("name", "")).strip()
                if 2 <= len(name) <= 60:
                    return name

    home = next((p for p in pages if p.page_type == "home"), pages[0] if pages else None)
    if home and home.title:
        # Split common title separators like "Postman: The World's Leading API Platform"
        parts = re.split(r"\s*[:|\-–—•]\s*", home.title)
        first = parts[0].strip() if parts else ""
        if 2 <= len(first) <= 45 and not first.lower().startswith(("welcome", "home", "build ", "the ")):
            return first
        if len(parts) > 1:
            last = parts[-1].strip()
            if 2 <= len(last) <= 35:
                return last

    # Final fallback: clean domain stem capitalized
    stem = domain.split(".")[0]
    return stem.capitalize() if stem else None


def _extract_leadership_fallback(pages: List[CrawlPage]) -> List[LeadershipMember]:
    """Extract ONLY clearly verifiable real leadership from JSON-LD or team/about pages."""
    members: List[LeadershipMember] = []
    seen: Set[str] = set()

    def _valid_person_name(raw_name: str) -> bool:
        name = " ".join(raw_name.split()).strip()
        if not _PERSON_NAME_RE.match(name):
            return False
        tokens = [t.lower().strip(".,'") for t in name.split()]
        if any(tok in _BAD_NAME_WORDS for tok in tokens):
            return False
        return True

    def _add(name: str, title: str, source_url: str, li_url: Optional[str] = None) -> None:
        clean_name = " ".join(name.split()).strip()
        if not _valid_person_name(clean_name):
            return
        key = clean_name.lower()
        if key in seen:
            return
        seen.add(key)
        members.append(
            LeadershipMember(
                name=clean_name,
                title=" ".join(title.split()).strip() or "Not specified",
                linkedin_url=normalize_linkedin_url(li_url) if li_url else None,
                source_url=source_url,
            )
        )

    # 1. Structured JSON-LD founders / employees / Person nodes
    for p in pages:
        for obj in p.json_ld_objects:
            obj_type = str(obj.get("@type", "")).lower()
            if obj_type == "person" and obj.get("name"):
                _add(
                    str(obj["name"]),
                    str(obj.get("jobTitle", "Not specified")),
                    p.url,
                    next(
                        (s for s in (obj.get("sameAs") or []) if isinstance(s, str) and "linkedin.com/in/" in s.lower()),
                        None,
                    )
                    if isinstance(obj.get("sameAs"), list)
                    else None,
                )
            for field, default_role in (("founder", "Founder"), ("founders", "Founder"), ("employee", "Team Member")):
                entries = obj.get(field)
                if isinstance(entries, dict):
                    entries = [entries]
                if isinstance(entries, list):
                    for item in entries:
                        if isinstance(item, dict) and item.get("name"):
                            _add(
                                str(item["name"]),
                                str(item.get("jobTitle") or default_role),
                                p.url,
                            )

    # 2. Adjacent Name + Title lines on dedicated leadership/team/about pages only
    # (Skip /careers job boards and /company investor pages to avoid false positives.)
    for p in pages:
        if p.page_type not in {"leadership", "team", "about"}:
            continue
        url_low = p.url.lower()
        if any(skip in url_low for skip in ("/careers", "/jobs", "/investors")):
            continue
        lines = [ln.strip("# >-• ").strip() for ln in p.clean_markdown.splitlines() if ln.strip()]
        # Skip pages that look like investor lists unless explicitly team/leadership
        for i in range(len(lines) - 1):
            candidate_name = lines[i]
            next_line = lines[i + 1]
            if len(candidate_name) <= 40 and len(next_line) <= 75:
                role_match = _ROLE_TITLE_RE.search(next_line)
                if role_match and _valid_person_name(candidate_name):
                    # Ensure role line doesn't refer to another company (e.g. "Vercel Founder")
                    role_words = next_line.split()
                    if len(role_words) <= 8 and not re.search(r",\s*ex-", next_line, re.I):
                        if re.match(r"^(Co-?Founder|Founder|CEO|CTO|COO|CPO|CFO|CRO|CMO|President|Chief|VP|Vice President|Head of)\b", next_line):
                            _add(candidate_name, next_line, p.url)

    return members[:12]


def extract_with_fallback(
    domain: str,
    pages: List[CrawlPage],
    raw_tokens_before: int,
    tokens_after: int,
) -> Tuple[LLMCompanyExtraction, TokenUsage]:
    """Deterministic, strictly grounded extractor used when OpenAI API key is unavailable."""
    valid_pages = [p for p in pages if not p.bot_blocked and p.clean_markdown.strip()]
    combined_text = "\n\n".join(p.clean_markdown for p in valid_pages)
    lower_text = combined_text.lower()

    company_name = _extract_company_name_fallback(domain, valid_pages)

    # Overview strictly from meta description / JSON-LD / opening paragraph
    overview_candidates: List[str] = []
    for p in valid_pages:
        for obj in p.json_ld_objects:
            desc = obj.get("description")
            if isinstance(desc, str) and len(desc.strip()) >= 40:
                overview_candidates.append(" ".join(desc.split()).strip())
        if p.meta_description and len(p.meta_description) >= 35:
            overview_candidates.append(p.meta_description.strip())

    # Add up to 2 substantive paragraphs from home/about pages
    for p in valid_pages:
        if p.page_type not in {"home", "about", "company"}:
            continue
        for line in p.clean_markdown.splitlines():
            ln = line.strip()
            if (
                ln.startswith(("#", "PAGE TITLE:", "META DESCRIPTION:", "- ", ">"))
                or len(ln) < 65
                or len(ln) > 360
            ):
                continue
            if any(skip in ln.lower() for skip in ("cookie", "all rights reserved", "privacy policy", "subscribe")):
                continue
            overview_candidates.append(ln)
            if len(overview_candidates) >= 4:
                break

    dedup_overview = _dedup_preserve_order(overview_candidates, limit=3)
    overview = _limit_to_two_sentences(" ".join(dedup_overview)[:700]) if dedup_overview else None

    # Industry detection strictly grounded in page text
    industry: Optional[str] = None
    best_hits = 0
    for label, keywords in _INDUSTRY_SIGNALS:
        hits = sum(lower_text.count(kw) for kw in keywords)
        if hits > best_hits:
            best_hits = hits
            industry = label

    # Products & services strictly from headings/features on crawled pages
    products: List[str] = []
    for p in valid_pages:
        if p.page_type not in {"home", "products", "pricing", "about"}:
            continue
        for line in p.clean_markdown.splitlines():
            ln = line.strip()
            if ln.startswith(("## ", "### ")):
                heading = re.sub(r"^#{1,4}\s*", "", ln).strip()
                # Keep concise feature/product headings; skip generic nav/section headers
                if 3 <= len(heading) <= 58 and heading.lower() not in {
                    "pricing", "about", "about us", "contact", "contact us", "features",
                    "resources", "company", "legal", "product", "products", "solutions",
                    "faq", "frequently asked questions", "get started", "ready to get started?",
                    "trusted by", "customers", "developers", "learn more", "developers love us",
                }:
                    if not heading.endswith("?") and len(heading.split()) <= 8:
                        products.append(heading)
    products = _dedup_preserve_order(products, limit=8)

    # Target audience strictly from explicit keyword presence
    audience: List[str] = []
    for label, keywords in _AUDIENCE_SIGNALS:
        if any(kw in lower_text for kw in keywords):
            audience.append(label)
    audience = _dedup_preserve_order(audience, limit=6)

    # ICP grounded strictly in observed audience + pricing/enterprise cues
    icp: Optional[str] = None
    if audience:
        has_enterprise = any(k in lower_text for k in ("enterprise", "soc 2", "sso", "hipaa", "dedicated"))
        has_free_tier = any(k in lower_text for k in ("free tier", "start free", "free plan", "open source"))
        tier_note = ""
        if has_free_tier and has_enterprise:
            tier_note = " Supports both self-serve adoption and enterprise-grade deployments."
        elif has_enterprise:
            tier_note = " Offers enterprise-focused security and scaling capabilities."
        elif has_free_tier:
            tier_note = " Offers self-serve/free entry points for rapid developer adoption."
        ind_part = f" in {industry}" if industry else ""
        icp = f"Organizations and teams seeking solutions{ind_part}, primarily serving {', '.join(audience[:3])}.{tier_note}"

    # Strictly real emails and LinkedIn URLs found in HTML
    public_emails = sorted({e for p in valid_pages for e in p.extracted_emails})
    linkedin_urls = sorted(
        {u for p in valid_pages for u in p.extracted_linkedin_urls},
        key=lambda u: (0 if "/company/" in u.lower() else 1, u.lower()),
    )
    leadership = _extract_leadership_fallback(valid_pages)

    gaps: List[str] = []
    if not industry:
        gaps.append("industry")
    if not overview:
        gaps.append("company_overview")
    if not products:
        gaps.append("products_and_services")
    if not public_emails:
        gaps.append("public_emails (not publicly listed on crawled pages)")
    if not leadership:
        gaps.append("leadership (not publicly listed on crawled pages)")
    if not linkedin_urls:
        gaps.append("linkedin_urls (not found on crawled pages)")
    gaps.append("llm_enrichment (no LLM API key configured; grounded extractive mode used)")

    parsed = LLMCompanyExtraction(
        company_name=company_name,
        industry=industry,
        company_overview=overview,
        products_and_services=products,
        target_audience=audience,
        ideal_customer_profile=icp,
        public_emails=public_emails,
        leadership=leadership,
        linkedin_urls=linkedin_urls,
        data_gaps=gaps,
    )
    usage = TokenUsage(
        model="extractive_fallback",
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        raw_tokens_before_cleaning=raw_tokens_before,
        tokens_after_cleaning=tokens_after,
        estimated_cost_usd=0.0,
    )
    return parsed, usage


_PROVIDER_BASE_URLS: Dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


class CompanyIntelligenceExtractor:
    """Extracts validated Pydantic company intelligence via OpenAI/Groq/Gemini/Anthropic/Ollama with fallback."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def _provider_config(self, provider: str) -> Tuple[str, str, Optional[str]]:
        """Return (api_key, model, base_url) for an OpenAI-compatible provider."""
        if provider == "openai":
            return (
                self.settings.openai_api_key,
                self.settings.openai_model,
                self.settings.openai_base_url or None,
            )
        if provider == "groq":
            return (
                self.settings.groq_api_key,
                self.settings.groq_model,
                _PROVIDER_BASE_URLS["groq"],
            )
        if provider == "gemini":
            return (
                self.settings.gemini_api_key,
                self.settings.gemini_model,
                _PROVIDER_BASE_URLS["gemini"],
            )
        if provider == "ollama":
            return (
                "ollama",
                self.settings.ollama_model,
                self.settings.ollama_base_url,
            )
        raise ValueError(f"Unsupported OpenAI-compatible provider: {provider}")

    def extract(
        self,
        domain: str,
        pages: List[CrawlPage],
        context_bundle: str,
        raw_tokens_before: int,
        tokens_after: int,
        prefer_llm: bool = True,
    ) -> Tuple[LLMCompanyExtraction, TokenUsage, str, List[str]]:
        """Run extraction and return (data, token_usage, extraction_mode, warnings)."""
        warnings: List[str] = []
        provider = self.settings.resolve_llm_provider() if prefer_llm else None

        if not prefer_llm or not provider:
            if prefer_llm and not provider:
                warnings.append(
                    "No LLM provider configured (set OPENAI_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, "
                    "ANTHROPIC_API_KEY, or LLM_PROVIDER=ollama) — ran grounded extractive fallback."
                )
            data, usage = extract_with_fallback(domain, pages, raw_tokens_before, tokens_after)
            return data, usage, "extractive_fallback", warnings

        try:
            if provider == "anthropic":
                data, usage = self._extract_with_anthropic(
                    domain=domain,
                    pages=pages,
                    context_bundle=context_bundle,
                    raw_tokens_before=raw_tokens_before,
                    tokens_after=tokens_after,
                )
            else:
                data, usage = self._extract_with_openai_compatible(
                    provider=provider,
                    domain=domain,
                    pages=pages,
                    context_bundle=context_bundle,
                    raw_tokens_before=raw_tokens_before,
                    tokens_after=tokens_after,
                )
            return data, usage, f"{provider}_llm", warnings
        except Exception as exc:
            msg = f"{provider} LLM extraction failed after retries ({exc}); fell back to grounded extractive mode."
            logger.warning("[%s] %s", domain, msg)
            warnings.append(msg)
            data, usage = extract_with_fallback(domain, pages, raw_tokens_before, tokens_after)
            return data, usage, "extractive_fallback", warnings

    def _extract_with_openai_compatible(
        self,
        provider: str,
        domain: str,
        pages: List[CrawlPage],
        context_bundle: str,
        raw_tokens_before: int,
        tokens_after: int,
    ) -> Tuple[LLMCompanyExtraction, TokenUsage]:
        """Call OpenAI, Groq, Gemini, or Ollama with strict Pydantic structured outputs."""
        import json

        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            OpenAI,
            RateLimitError,
        )

        api_key, model, base_url = self._provider_config(provider)
        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.settings.openai_timeout_seconds,
            "max_retries": 0,  # Managed explicitly below for transparent logging
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

        user_prompt = (
            f"Target Company Domain: {domain}\n"
            f"Crawled Pages Count: {len(pages)}\n\n"
            "Extract verified structured company intelligence strictly from the crawled content below.\n\n"
            f"{context_bundle}"
        )

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.settings.openai_max_retries + 1):
            try:
                parsed: Optional[LLMCompanyExtraction] = None
                response: Any = None
                try:
                    response = client.beta.chat.completions.parse(
                        model=model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        response_format=LLMCompanyExtraction,
                        temperature=0.1,
                    )
                    parsed = response.choices[0].message.parsed
                except Exception as parse_exc:
                    # Fallback to standard JSON-object mode for providers that lack beta .parse()
                    if provider == "openai":
                        raise parse_exc
                    schema_hint = json.dumps(LLMCompanyExtraction.model_json_schema())
                    response = client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "system",
                                "content": f"{SYSTEM_PROMPT}\n\nRespond ONLY with valid JSON matching this schema:\n{schema_hint}",
                            },
                            {"role": "user", "content": user_prompt},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.1,
                    )
                    raw_content = response.choices[0].message.content or ""
                    parsed = LLMCompanyExtraction.model_validate_json(raw_content)

                if parsed is None:
                    raise ValueError("LLM returned empty structured output.")

                prompt_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
                comp_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
                total_tok = int(getattr(response.usage, "total_tokens", prompt_tok + comp_tok) or 0)
                cost = 0.0 if provider == "ollama" else estimate_cost_usd(model, prompt_tok, comp_tok)

                verified = _verify_grounding(parsed, pages, context_bundle)
                token_usage = TokenUsage(
                    model=model,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    total_tokens=total_tok,
                    raw_tokens_before_cleaning=raw_tokens_before,
                    tokens_after_cleaning=tokens_after,
                    estimated_cost_usd=cost,
                )
                return verified, token_usage
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
                backoff = min(15.0, 1.5 * (2 ** (attempt - 1)))
                logger.warning(
                    "[%s] %s transient error (attempt %d/%d): %s — retrying in %.1fs",
                    domain,
                    provider,
                    attempt,
                    self.settings.openai_max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
            except Exception as exc:
                last_exc = exc
                break

        raise RuntimeError(str(last_exc) if last_exc else f"Unknown {provider} API failure")

    def _extract_with_anthropic(
        self,
        domain: str,
        pages: List[CrawlPage],
        context_bundle: str,
        raw_tokens_before: int,
        tokens_after: int,
    ) -> Tuple[LLMCompanyExtraction, TokenUsage]:
        """Call Anthropic Claude with strict tool-use JSON Schema structured output."""
        import anthropic

        client = anthropic.Anthropic(
            api_key=self.settings.anthropic_api_key,
            timeout=self.settings.openai_timeout_seconds,
        )
        tool_name = "record_company_intelligence"
        user_prompt = (
            f"Target Company Domain: {domain}\n"
            f"Crawled Pages Count: {len(pages)}\n\n"
            "Extract verified structured company intelligence strictly from the crawled content below "
            f"by calling the `{tool_name}` tool.\n\n{context_bundle}"
        )
        response = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=1500,
            temperature=0.1,
            system=SYSTEM_PROMPT,
            tools=[
                {
                    "name": tool_name,
                    "description": "Record verified structured company intelligence.",
                    "input_schema": LLMCompanyExtraction.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user_prompt}],
        )
        tool_block = next((b for b in response.content if getattr(b, "type", "") == "tool_use"), None)
        if not tool_block or not isinstance(tool_block.input, dict):
            raise ValueError("Anthropic response did not contain structured tool_use output.")

        parsed = LLMCompanyExtraction.model_validate(tool_block.input)
        prompt_tok = int(getattr(response.usage, "input_tokens", 0) or 0)
        comp_tok = int(getattr(response.usage, "output_tokens", 0) or 0)
        total_tok = prompt_tok + comp_tok
        cost = estimate_cost_usd(self.settings.anthropic_model, prompt_tok, comp_tok)
        verified = _verify_grounding(parsed, pages, context_bundle)
        return verified, TokenUsage(
            model=self.settings.anthropic_model,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            raw_tokens_before_cleaning=raw_tokens_before,
            tokens_after_cleaning=tokens_after,
            estimated_cost_usd=cost,
        )

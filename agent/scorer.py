"""Deterministic, explainable confidence scoring (0.0–1.0)."""

from __future__ import annotations

from typing import List, Tuple

from agent.schemas import ConfidenceBreakdown, LeadershipMember


def calculate_confidence(
    pages_crawled: int,
    company_name: str | None,
    industry: str | None,
    company_overview: str | None,
    products_and_services: List[str],
    target_audience: List[str],
    ideal_customer_profile: str | None,
    public_emails: List[str],
    linkedin_urls: List[str],
    leadership: List[LeadershipMember],
    extraction_mode: str,
    bot_blocked: bool = False,
) -> Tuple[float, ConfidenceBreakdown]:
    """Compute a grounded, transparent confidence score between 0.0 and 1.0.

    Weights:
    - Crawl coverage (0.20): number of distinct valid pages crawled
    - Core profile completeness (0.40): name, industry, overview, products, audience, ICP
    - Contact verification (0.15): public business emails and/or LinkedIn company URLs
    - Leadership verification (0.10): publicly verified leadership members
    - Extraction method factor (0.15): OpenAI LLM vs grounded extractive fallback
    """
    # 1. Crawl coverage (up to 4+ pages -> 1.0)
    if pages_crawled <= 0:
        crawl_score = 0.0
    else:
        crawl_score = min(1.0, pages_crawled / 4.0)

    # 2. Core profile completeness
    core_points = 0.0
    if company_name and company_name.strip():
        core_points += 0.20
    if industry and industry.strip():
        core_points += 0.15
    if company_overview and len(company_overview.strip()) >= 40:
        core_points += 0.25
    if products_and_services:
        core_points += 0.18 if len(products_and_services) >= 2 else 0.10
    if target_audience:
        core_points += 0.12
    if ideal_customer_profile and len(ideal_customer_profile.strip()) >= 20:
        core_points += 0.10
    core_score = min(1.0, core_points)

    # 3. Contact verification (strictly real extracted items)
    contact_points = 0.0
    if public_emails:
        contact_points += 0.55
    if linkedin_urls:
        contact_points += 0.45
    contact_score = min(1.0, contact_points)

    # 4. Leadership verification
    if not leadership:
        leadership_score = 0.0
    elif len(leadership) == 1:
        leadership_score = 0.55
    else:
        leadership_score = min(1.0, 0.55 + 0.15 * min(3, len(leadership) - 1))

    # 5. Extraction method factor
    if extraction_mode.endswith("_llm") or extraction_mode == "openai_llm":
        method_score = 1.0
    elif extraction_mode == "extractive_fallback":
        method_score = 0.65
    else:
        method_score = 0.0

    overall = (
        0.20 * crawl_score
        + 0.40 * core_score
        + 0.15 * contact_score
        + 0.10 * leadership_score
        + 0.15 * method_score
    )

    if bot_blocked:
        overall = min(overall, 0.35)
    if pages_crawled <= 0:
        overall = 0.0

    overall = round(max(0.0, min(1.0, overall)), 3)
    breakdown = ConfidenceBreakdown(
        crawl_coverage=round(crawl_score, 3),
        core_profile_completeness=round(core_score, 3),
        contact_verification=round(contact_score, 3),
        leadership_verification=round(leadership_score, 3),
        extraction_method_factor=round(method_score, 3),
        overall=overall,
    )
    return overall, breakdown

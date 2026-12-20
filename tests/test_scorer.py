"""Tests for confidence scoring logic."""

from agent.schemas import LeadershipMember
from agent.scorer import calculate_confidence


def test_confidence_zero_when_no_pages():
    score, bd = calculate_confidence(
        pages_crawled=0,
        company_name="Acme",
        industry="SaaS",
        company_overview="Long enough description for testing purposes.",
        products_and_services=["API"],
        target_audience=["Devs"],
        ideal_customer_profile="Software engineering teams.",
        public_emails=["hi@acme.io"],
        linkedin_urls=["https://linkedin.com/company/acme"],
        leadership=[LeadershipMember(name="Jane Doe", title="CEO")],
        extraction_mode="openai_llm",
    )
    assert score == 0.0
    assert bd.crawl_coverage == 0.0


def test_confidence_full_llm_beats_fallback():
    kwargs = dict(
        pages_crawled=5,
        company_name="Acme",
        industry="Developer Tools",
        company_overview="Acme builds reliable cloud APIs for engineering teams worldwide.",
        products_and_services=["API Studio", "Monitoring"],
        target_audience=["Developers", "Enterprise"],
        ideal_customer_profile="Mid-market and enterprise engineering organizations.",
        public_emails=["hello@acme.io"],
        linkedin_urls=["https://linkedin.com/company/acme"],
        leadership=[
            LeadershipMember(name="Jane Doe", title="CEO"),
            LeadershipMember(name="John Smith", title="CTO"),
        ],
    )
    llm_score, _ = calculate_confidence(extraction_mode="openai_llm", **kwargs)
    fb_score, _ = calculate_confidence(extraction_mode="extractive_fallback", **kwargs)
    assert 0.9 <= llm_score <= 1.0
    assert 0.75 <= fb_score < llm_score


def test_confidence_capped_when_bot_blocked():
    score, _ = calculate_confidence(
        pages_crawled=1,
        company_name="BlockedCo",
        industry="SaaS",
        company_overview="Blocked company overview with enough text to pass length check.",
        products_and_services=["App"],
        target_audience=["Teams"],
        ideal_customer_profile="Teams needing apps in SaaS.",
        public_emails=[],
        linkedin_urls=[],
        leadership=[],
        extraction_mode="extractive_fallback",
        bot_blocked=True,
    )
    assert score <= 0.35

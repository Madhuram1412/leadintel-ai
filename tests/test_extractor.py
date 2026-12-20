"""Tests for pricing, grounding verification, fallback extraction, and mocked OpenAI LLM."""

from agent.cleaner import clean_html_to_page
from agent.extractor import _verify_grounding, extract_with_fallback
from agent.pricing import estimate_cost_usd
from agent.schemas import LeadershipMember, LLMCompanyExtraction


def test_estimate_cost_usd():
    assert estimate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert estimate_cost_usd("extractive_fallback", 5000, 500) == 0.0
    assert estimate_cost_usd("gpt-4o-mini", 0, 0) == 0.0


def test_verify_grounding_drops_hallucinations():
    html = (
        "<html><head><title>RealCo</title></head><body>"
        "<p>Contact us at real@realco.io. CEO Jane Real leads our team.</p>"
        "<a href='https://linkedin.com/company/realco'>LinkedIn</a>"
        "</body></html>"
    )
    page = clean_html_to_page("https://realco.io", html, page_type="home")
    llm_output = LLMCompanyExtraction(
        company_name="RealCo",
        industry="Software",
        company_overview="RealCo builds software.",
        public_emails=["real@realco.io", "fake@hallucinated.io"],
        linkedin_urls=["https://linkedin.com/company/realco", "https://linkedin.com/company/fake"],
        leadership=[
            LeadershipMember(name="Jane Real", title="CEO", source_url="https://realco.io"),
            LeadershipMember(name="Ghost Fake", title="CTO", source_url="https://realco.io"),
        ],
    )
    verified = _verify_grounding(llm_output, [page], page.clean_markdown)
    assert verified.public_emails == ["real@realco.io"]
    assert verified.linkedin_urls == ["https://www.linkedin.com/company/realco"] or any(
        "linkedin.com/company/realco" in u for u in verified.linkedin_urls
    )
    assert all("fake" not in u for u in verified.linkedin_urls)
    assert [m.name for m in verified.leadership] == ["Jane Real"]


def test_grounded_fallback_extraction_no_fabrication():
    html = (
        "<html><head><title>VoiceBot AI: Voice AI Platform</title>"
        "<meta name='description' content='VoiceBot AI helps developers build voice agents with low latency telephony.'/></head>"
        "<body><main><h1>Voice AI for Developers</h1>"
        "<h2>Low-Latency Voice Agents</h2>"
        "<p>Engineering teams use VoiceBot AI to deploy conversational AI across enterprise phone systems.</p>"
        "</main></body></html>"
    )
    page = clean_html_to_page("https://voicebot.example", html, page_type="home")
    extracted, usage = extract_with_fallback("voicebot.example", [page], 400, 120)
    assert extracted.company_name == "VoiceBot AI"
    assert "Voice AI" in (extracted.industry or "")
    assert extracted.public_emails == []
    assert extracted.leadership == []
    assert usage.total_tokens == 0
    assert usage.estimated_cost_usd == 0.0
    assert any("public_emails" in g for g in extracted.data_gaps)

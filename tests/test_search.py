"""Unit tests for optional Tavily / SerpAPI LinkedIn search enrichment."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agent.schemas import LeadershipMember
from agent.search import LinkedInSearchEnricher, is_valid_linkedin_profile_url
from utils.config import get_settings


def _make_settings(**overrides):
    base = get_settings()
    kwargs = {f: getattr(base, f) for f in base.__dataclass_fields__}
    kwargs["tavily_api_key"] = ""
    kwargs["serpapi_api_key"] = ""
    kwargs.update(overrides)
    return base.__class__(**kwargs)


def test_is_valid_linkedin_profile_url():
    assert is_valid_linkedin_profile_url("https://www.linkedin.com/in/abhinavasthana")
    assert is_valid_linkedin_profile_url("https://in.linkedin.com/in/ankit-sobti/?trk=foo")
    assert not is_valid_linkedin_profile_url("https://www.linkedin.com/company/postman-platform")
    assert not is_valid_linkedin_profile_url("https://example.com/in/someone")
    assert not is_valid_linkedin_profile_url("")


def test_enrich_noop_when_no_search_key():
    settings = _make_settings()
    enricher = LinkedInSearchEnricher(settings)
    members = [LeadershipMember(name="Abhinav Asthana", title="Founder")]
    updated, urls, warnings = enricher.enrich_leadership("Postman", "postman.com", members)
    assert enricher.active_provider is None
    assert updated[0].linkedin_url is None
    assert urls == []
    assert warnings == []


def test_enrich_via_tavily_matches_person():
    settings = _make_settings(tavily_api_key="tvly-test-key-123456")
    enricher = LinkedInSearchEnricher(settings)
    members = [LeadershipMember(name="Abhinav Asthana", title="Founder")]

    fake_response = MagicMock()
    fake_response.raise_for_status.return_value = None
    fake_response.json.return_value = {
        "results": [
            {
                "title": "Someone Else - Postman",
                "url": "https://www.linkedin.com/in/someone-else",
            },
            {
                "title": "Abhinav Asthana - Co-Founder & CEO at Postman",
                "url": "https://www.linkedin.com/in/abhinavasthana?trk=public",
            },
        ]
    }

    with patch("agent.search.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = fake_response
        updated, urls, warnings = enricher.enrich_leadership("Postman", "postman.com", members)

    assert updated[0].linkedin_url == "https://www.linkedin.com/in/abhinavasthana"
    assert urls == ["https://www.linkedin.com/in/abhinavasthana"]
    assert warnings == []


def test_enrich_via_serpapi_handles_failure_gracefully():
    settings = _make_settings(serpapi_api_key="serp-test-key-123456")
    enricher = LinkedInSearchEnricher(settings)
    members = [LeadershipMember(name="Abhinav Asthana", title="Founder")]

    with patch("agent.search.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.get.side_effect = RuntimeError("timeout")
        updated, urls, warnings = enricher.enrich_leadership("Postman", "postman.com", members)

    assert updated[0].linkedin_url is None
    assert urls == []
    assert len(warnings) == 1
    assert "serpapi" in warnings[0]

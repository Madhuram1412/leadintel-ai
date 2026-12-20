"""Tests for SQLite persistence and JSON/CSV export utilities."""

from pathlib import Path

from agent.schemas import (
    CompanyIntelligence,
    ExtractionRunSummary,
    LeadershipMember,
    SourceReference,
    TokenUsage,
)
from backend.database import Database
from utils.exporters import export_csv, export_json, records_to_csv_string, records_to_json_string


def _sample_record() -> tuple[ExtractionRunSummary, CompanyIntelligence]:
    summary = ExtractionRunSummary(
        run_id="run_test_001",
        started_at="2026-12-20T08:00:00+00:00",
        completed_at="2026-12-20T08:00:05+00:00",
        domains_requested=["acme.io"],
        total_domains=1,
        succeeded=1,
        extraction_mode="openai_llm",
        model_used="gpt-4o-mini",
        total_prompt_tokens=1000,
        total_completion_tokens=200,
        total_tokens=1200,
        total_cost_usd=0.00027,
        duration_seconds=5.0,
    )
    company = CompanyIntelligence(
        domain="acme.io",
        website_url="https://acme.io",
        status="success",
        extraction_mode="openai_llm",
        company_name="Acme Inc",
        industry="Developer Tools",
        company_overview="Acme builds API automation tools for modern engineering teams.",
        products_and_services=["API Hub", "Test Runner"],
        target_audience=["Developers", "Enterprise"],
        ideal_customer_profile="Engineering orgs shipping microservices.",
        public_emails=["hello@acme.io"],
        linkedin_urls=["https://www.linkedin.com/company/acme"],
        leadership=[
            LeadershipMember(
                name="Alice Founder",
                title="CEO",
                linkedin_url="https://www.linkedin.com/in/alice-founder",
                source_url="https://acme.io/about",
            )
        ],
        confidence_score=0.92,
        source_references=[
            SourceReference(
                url="https://acme.io",
                page_type="home",
                title="Acme Inc",
                http_status=200,
                render_engine="playwright:chrome",
                char_count=1200,
                tokens_estimate=300,
            )
        ],
        pages_crawled_count=1,
        token_usage=TokenUsage(
            model="gpt-4o-mini",
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            raw_tokens_before_cleaning=4000,
            tokens_after_cleaning=1000,
            estimated_cost_usd=0.00027,
        ),
    )
    return summary, company


def test_database_crud_and_analytics(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    summary, company = _sample_record()
    db.save_run(summary, [company])

    runs = db.list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run_test_001"

    latest = db.get_latest_companies()
    assert len(latest) == 1
    assert latest[0].company_name == "Acme Inc"
    assert latest[0].leadership[0].name == "Alice Founder"

    leaders = db.get_leadership_directory()
    assert len(leaders) == 1
    assert leaders[0]["title"] == "CEO"

    analytics = db.get_analytics_summary()
    assert analytics["unique_domains"] == 1
    assert analytics["token_savings_pct"] == 75.0
    assert analytics["total_tokens"] == 1200

    assert db.delete_run("run_test_001") is True
    assert db.list_runs() == []


def test_exporters(tmp_path: Path):
    _, company = _sample_record()
    json_path = export_json([company], tmp_path / "out.json")
    csv_path = export_csv([company], tmp_path / "out.csv")
    assert json_path.exists() and csv_path.exists()
    assert '"Acme Inc"' in records_to_json_string([company])
    csv_text = records_to_csv_string([company])
    assert "acme.io" in csv_text
    assert "Alice Founder (CEO)" in csv_text

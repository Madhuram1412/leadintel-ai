"""Pydantic v2 schemas for structured company intelligence extraction."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class LeadershipMember(BaseModel):
    """Publicly listed leadership or team member extracted from a company site."""

    name: str = Field(..., min_length=2, description="Full name as publicly listed.")
    title: str = Field(default="Not specified", description="Role or designation.")
    linkedin_url: Optional[str] = Field(
        default=None, description="Public LinkedIn profile URL if found on site."
    )
    source_url: Optional[str] = Field(
        default=None, description="Source page URL verifying this person."
    )

    @field_validator("name", "title", mode="before")
    @classmethod
    def _clean_text(cls, value: Any) -> str:
        return " ".join(str(value or "").split()).strip()

    @field_validator("linkedin_url", mode="before")
    @classmethod
    def _clean_linkedin(cls, value: Any) -> Optional[str]:
        if not value:
            return None
        url = str(value).strip()
        if "linkedin.com/" not in url.lower():
            return None
        return url


class SourceReference(BaseModel):
    """Metadata for a crawled source page preserved for verification."""

    url: str
    page_type: str = "other"
    title: str = ""
    http_status: int = 0
    render_engine: str = "unknown"
    char_count: int = 0
    tokens_estimate: int = 0


class CrawlPage(BaseModel):
    """Internal representation of a single crawled and cleaned web page."""

    url: str
    page_type: str = "home"
    title: str = ""
    meta_description: str = ""
    clean_markdown: str = ""
    raw_char_count: int = 0
    clean_char_count: int = 0
    tokens_estimate: int = 0
    extracted_emails: List[str] = Field(default_factory=list)
    extracted_linkedin_urls: List[str] = Field(default_factory=list)
    json_ld_objects: List[Dict[str, Any]] = Field(default_factory=list)
    http_status: int = 0
    render_engine: str = "playwright"
    bot_blocked: bool = False
    error: Optional[str] = None


class TokenUsage(BaseModel):
    """Token consumption and estimated API cost tracking."""

    model: str = "none"
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    raw_tokens_before_cleaning: int = Field(default=0, ge=0)
    tokens_after_cleaning: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class ConfidenceBreakdown(BaseModel):
    """Explainable breakdown of the 0.0–1.0 confidence score."""

    crawl_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    core_profile_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    contact_verification: float = Field(default=0.0, ge=0.0, le=1.0)
    leadership_verification: float = Field(default=0.0, ge=0.0, le=1.0)
    extraction_method_factor: float = Field(default=0.0, ge=0.0, le=1.0)
    overall: float = Field(default=0.0, ge=0.0, le=1.0)


class LLMCompanyExtraction(BaseModel):
    """Strict structured output schema requested from the OpenAI LLM."""

    company_name: Optional[str] = Field(
        default=None, description="Official company name found in the provided website content."
    )
    industry: Optional[str] = Field(
        default=None, description="Primary industry/sector supported by the website content."
    )
    company_overview: Optional[str] = Field(
        default=None,
        description="Concise factual 2-sentence summary of what the company does, strictly grounded in crawled content.",
    )
    products_and_services: List[str] = Field(
        default_factory=list,
        description="Key products, platform features, or services explicitly mentioned.",
    )
    target_audience: List[str] = Field(
        default_factory=list,
        description="Audience segments explicitly served (e.g., developers, enterprise teams).",
    )
    ideal_customer_profile: Optional[str] = Field(
        default=None,
        description="Concise ICP description inferred strictly from product/pricing/audience pages.",
    )
    public_emails: List[str] = Field(
        default_factory=list,
        description="ONLY public business email addresses explicitly present in the crawled text.",
    )
    leadership: List[LeadershipMember] = Field(
        default_factory=list,
        description="ONLY real leadership/executives explicitly named on the crawled pages.",
    )
    linkedin_urls: List[str] = Field(
        default_factory=list,
        description="ONLY public LinkedIn URLs explicitly present in the crawled text/links.",
    )
    data_gaps: List[str] = Field(
        default_factory=list,
        description="Fields that could not be verified from the crawled website pages.",
    )


class CompanyIntelligence(BaseModel):
    """Complete validated intelligence profile for a single company domain."""

    domain: str
    website_url: str
    status: Literal["success", "partial", "blocked", "failed"] = "success"
    extraction_mode: Literal[
        "openai_llm",
        "groq_llm",
        "gemini_llm",
        "anthropic_llm",
        "ollama_llm",
        "extractive_fallback",
        "none",
    ] = "none"

    company_name: Optional[str] = None
    industry: Optional[str] = None
    company_overview: Optional[str] = None
    products_and_services: List[str] = Field(default_factory=list)
    target_audience: List[str] = Field(default_factory=list)
    ideal_customer_profile: Optional[str] = None
    public_emails: List[str] = Field(default_factory=list)
    leadership: List[LeadershipMember] = Field(default_factory=list)
    linkedin_urls: List[str] = Field(default_factory=list)

    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    data_gaps: List[str] = Field(default_factory=list)

    source_references: List[SourceReference] = Field(default_factory=list)
    discovered_pages_count: int = 0
    pages_crawled_count: int = 0
    robots_status: str = "not_checked"
    bot_blocked: bool = False
    warnings: List[str] = Field(default_factory=list)
    error_message: Optional[str] = None

    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    extracted_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @field_validator("confidence_score", mode="before")
    @classmethod
    def _round_confidence(cls, value: Any) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 0.0
        return round(max(0.0, min(1.0, num)), 3)


class ExtractionRunSummary(BaseModel):
    """Summary metadata for a batch autonomous extraction run."""

    run_id: str
    started_at: str
    completed_at: Optional[str] = None
    domains_requested: List[str] = Field(default_factory=list)
    total_domains: int = 0
    succeeded: int = 0
    partial: int = 0
    blocked: int = 0
    failed: int = 0
    extraction_mode: str = "extractive_fallback"
    model_used: str = "none"
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    duration_seconds: float = 0.0
    output_json_path: Optional[str] = None
    output_csv_path: Optional[str] = None


class ExtractionRunResult(BaseModel):
    """Full result of executing the LeadIntel AI agent workflow."""

    summary: ExtractionRunSummary
    companies: List[CompanyIntelligence] = Field(default_factory=list)

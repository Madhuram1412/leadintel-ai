"""Autonomous 12-step agentic workflow orchestrator for LeadIntel AI."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from agent.cleaner import build_llm_context_bundle
from agent.crawler import AutonomousCrawler
from agent.extractor import CompanyIntelligenceExtractor
from agent.search import LinkedInSearchEnricher
from agent.schemas import (
    CompanyIntelligence,
    ExtractionRunResult,
    ExtractionRunSummary,
    SourceReference,
    TokenUsage,
)
from agent.scorer import calculate_confidence
from utils.config import Settings, get_settings
from utils.exporters import export_csv, export_json
from utils.logger import get_logger
from utils.validators import parse_domain_batch, validate_domain

logger = get_logger("leadintel.workflow")

ProgressCallback = Callable[[str, float], None]


class LeadIntelWorkflow:
    """Orchestrates the end-to-end 12-step company intelligence extraction pipeline.

    Steps:
      1. Accept company domains
      2. Validate input & enforce SSRF protection
      3. Launch browser automation (Playwright w/ httpx fallback)
      4. Discover relevant pages (About, Team, Leadership, Contact, Company, Pricing)
      5. Crawl and extract raw HTML content
      6. Clean HTML & preprocess to token-optimized Markdown
      7. Send optimized context to LLM (or grounded extractive fallback)
      8. Extract structured company intelligence
      9. Validate results using Pydantic schemas
     10. Calculate explainable confidence scores (0.0–1.0)
     11. Track token usage and estimated API costs
     12. Persist to SQLite and export JSON / CSV
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.extractor = CompanyIntelligenceExtractor(self.settings)
        self.search_enricher = LinkedInSearchEnricher(self.settings)

    def run(
        self,
        domains: Sequence[str],
        use_playwright: Optional[bool] = None,
        max_pages: Optional[int] = None,
        prefer_llm: bool = True,
        verify_dns: bool = True,
        persist_db: bool = True,
        export_files: bool = True,
        output_json_path: Optional[Path] = None,
        output_csv_path: Optional[Path] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> ExtractionRunResult:
        """Execute autonomous intelligence extraction across a batch of company domains."""
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        cleaned_inputs = parse_domain_batch(domains)
        results: List[CompanyIntelligence] = []
        total = max(1, len(cleaned_inputs))

        def _notify(msg: str, frac: float) -> None:
            logger.info(msg)
            if progress_callback:
                try:
                    progress_callback(msg, max(0.0, min(1.0, frac)))
                except Exception:
                    pass

        _notify(f"[{run_id}] Starting LeadIntel AI pipeline for {len(cleaned_inputs)} domain(s)...", 0.02)

        for idx, raw_domain in enumerate(cleaned_inputs):
            base_frac = idx / total
            step_span = 0.90 / total
            domain_start = time.perf_counter()

            # Step 2: Validate input & SSRF check
            _notify(f"[{raw_domain}] Step 1-2/12: Validating domain & SSRF guard...", base_frac + step_span * 0.08)
            validation = validate_domain(raw_domain, verify_dns=verify_dns)
            if not validation.is_valid or not validation.normalized_domain or not validation.canonical_url:
                results.append(
                    CompanyIntelligence(
                        domain=str(raw_domain).strip(),
                        website_url="",
                        status="failed",
                        extraction_mode="none",
                        confidence_score=0.0,
                        error_message=validation.error or "Invalid domain.",
                        warnings=[validation.error or "Domain validation failed."],
                        data_gaps=["all_fields (invalid or blocked domain)"],
                        duration_seconds=round(time.perf_counter() - domain_start, 2),
                    )
                )
                _notify(f"[{raw_domain}] Rejected: {validation.error}", base_frac + step_span)
                continue

            domain = validation.normalized_domain
            canonical_url = validation.canonical_url

            try:
                # Steps 3–6: Browser launch, discovery, crawling, HTML cleaning
                crawler = AutonomousCrawler(
                    settings=self.settings,
                    use_playwright=use_playwright,
                    max_pages=max_pages,
                    progress_callback=lambda m, b=base_frac, s=step_span: _notify(m, b + s * 0.45),
                )
                crawl = crawler.crawl_domain(domain=domain, canonical_url=canonical_url)

                valid_pages = [p for p in crawl.pages if not p.bot_blocked and p.clean_markdown.strip()]
                if not valid_pages:
                    status = "blocked" if crawl.bot_blocked else "failed"
                    err_msg = crawl.error_message or (
                        "Bot protection blocked crawling." if crawl.bot_blocked else "No content extracted."
                    )
                    results.append(
                        CompanyIntelligence(
                            domain=domain,
                            website_url=canonical_url,
                            status=status,
                            extraction_mode="none",
                            confidence_score=0.0,
                            source_references=[
                                SourceReference(
                                    url=p.url,
                                    page_type=p.page_type,
                                    title=p.title,
                                    http_status=p.http_status,
                                    render_engine=p.render_engine,
                                    char_count=p.clean_char_count,
                                    tokens_estimate=p.tokens_estimate,
                                )
                                for p in crawl.pages
                            ],
                            discovered_pages_count=len(crawl.discovered_urls),
                            pages_crawled_count=len(crawl.pages),
                            robots_status=crawl.robots_status,
                            bot_blocked=crawl.bot_blocked,
                            warnings=crawl.warnings,
                            error_message=err_msg,
                            data_gaps=["all_fields (crawl blocked or failed)"],
                            duration_seconds=round(time.perf_counter() - domain_start, 2),
                        )
                    )
                    _notify(f"[{domain}] Completed with status={status}: {err_msg}", base_frac + step_span)
                    continue

                # Step 6: Assemble token-optimized Markdown bundle
                _notify(
                    f"[{domain}] Step 6/12: Optimizing {len(valid_pages)} page(s) into Markdown context...",
                    base_frac + step_span * 0.65,
                )
                context_bundle, raw_tokens_est, final_tokens_est = build_llm_context_bundle(
                    valid_pages,
                    max_total_tokens=self.settings.max_total_llm_tokens,
                )

                # Steps 7–9: LLM extraction (or grounded fallback) & Pydantic validation
                _notify(
                    f"[{domain}] Step 7-9/12: Extracting structured intelligence ({final_tokens_est} ctx tokens)...",
                    base_frac + step_span * 0.80,
                )
                extracted, token_usage, mode, ext_warnings = self.extractor.extract(
                    domain=domain,
                    pages=valid_pages,
                    context_bundle=context_bundle,
                    raw_tokens_before=raw_tokens_est,
                    tokens_after=final_tokens_est,
                    prefer_llm=prefer_llm,
                )

                # Optional Bonus Step: Enrich missing founder LinkedIn URLs via Tavily / SerpAPI
                search_warnings: List[str] = []
                if extracted.leadership and self.search_enricher.active_provider:
                    _notify(
                        f"[{domain}] Enriching missing founder LinkedIn URLs via {self.search_enricher.active_provider}...",
                        base_frac + step_span * 0.88,
                    )
                    updated_leaders, found_urls, search_warnings = self.search_enricher.enrich_leadership(
                        company_name=extracted.company_name,
                        domain=domain,
                        leadership=extracted.leadership,
                    )
                    extracted.leadership = updated_leaders
                    existing_li = set(extracted.linkedin_urls)
                    for url in found_urls:
                        if url not in existing_li:
                            extracted.linkedin_urls.append(url)
                            existing_li.add(url)

                # Step 10: Explainable confidence score
                conf_score, conf_breakdown = calculate_confidence(
                    pages_crawled=len(valid_pages),
                    company_name=extracted.company_name,
                    industry=extracted.industry,
                    company_overview=extracted.company_overview,
                    products_and_services=extracted.products_and_services,
                    target_audience=extracted.target_audience,
                    ideal_customer_profile=extracted.ideal_customer_profile,
                    public_emails=extracted.public_emails,
                    linkedin_urls=extracted.linkedin_urls,
                    leadership=extracted.leadership,
                    extraction_mode=mode,
                    bot_blocked=crawl.bot_blocked,
                )

                sources = [
                    SourceReference(
                        url=p.url,
                        page_type=p.page_type,
                        title=p.title,
                        http_status=p.http_status,
                        render_engine=p.render_engine,
                        char_count=p.clean_char_count,
                        tokens_estimate=p.tokens_estimate,
                    )
                    for p in valid_pages
                ]

                status = "success" if len(valid_pages) >= 2 and extracted.company_overview else "partial"
                if crawl.bot_blocked:
                    status = "blocked"

                # Step 11: Record complete validated result with token usage & cost
                record = CompanyIntelligence(
                    domain=domain,
                    website_url=canonical_url,
                    status=status,
                    extraction_mode=mode,  # type: ignore[arg-type]
                    company_name=extracted.company_name,
                    industry=extracted.industry,
                    company_overview=extracted.company_overview,
                    products_and_services=extracted.products_and_services,
                    target_audience=extracted.target_audience,
                    ideal_customer_profile=extracted.ideal_customer_profile,
                    public_emails=extracted.public_emails,
                    leadership=extracted.leadership,
                    linkedin_urls=extracted.linkedin_urls,
                    confidence_score=conf_score,
                    confidence_breakdown=conf_breakdown,
                    data_gaps=extracted.data_gaps,
                    source_references=sources,
                    discovered_pages_count=len(crawl.discovered_urls),
                    pages_crawled_count=len(valid_pages),
                    robots_status=crawl.robots_status,
                    bot_blocked=crawl.bot_blocked,
                    warnings=crawl.warnings + ext_warnings + search_warnings,
                    token_usage=token_usage,
                    duration_seconds=round(time.perf_counter() - domain_start, 2),
                )
                results.append(record)
                _notify(
                    f"[{domain}] Done ({status}, conf={conf_score:.2f}, pages={len(valid_pages)}, mode={mode}).",
                    base_frac + step_span,
                )
            except Exception as exc:
                logger.exception("[%s] Unhandled workflow error", domain)
                results.append(
                    CompanyIntelligence(
                        domain=domain,
                        website_url=canonical_url,
                        status="failed",
                        extraction_mode="none",
                        confidence_score=0.0,
                        error_message=str(exc),
                        warnings=[f"Unexpected pipeline error: {exc}"],
                        token_usage=TokenUsage(),
                        duration_seconds=round(time.perf_counter() - domain_start, 2),
                    )
                )
                _notify(f"[{domain}] Failed with error: {exc}", base_frac + step_span)

        # Build run summary
        completed_at = datetime.now(timezone.utc).isoformat()
        total_duration = round(time.perf_counter() - t0, 2)
        modes_used = {r.extraction_mode for r in results if r.extraction_mode != "none"}
        if "openai_llm" in modes_used and "extractive_fallback" in modes_used:
            run_mode = "mixed"
        elif "openai_llm" in modes_used:
            run_mode = "openai_llm"
        elif "extractive_fallback" in modes_used:
            run_mode = "extractive_fallback"
        else:
            run_mode = "none"

        model_used = self.settings.openai_model if "openai_llm" in modes_used else "extractive_fallback"

        json_out = output_json_path or self.settings.output_json_path
        csv_out = output_csv_path or self.settings.output_csv_path

        summary = ExtractionRunSummary(
            run_id=run_id,
            started_at=started_at,
            completed_at=completed_at,
            domains_requested=cleaned_inputs,
            total_domains=len(results),
            succeeded=sum(1 for r in results if r.status == "success"),
            partial=sum(1 for r in results if r.status == "partial"),
            blocked=sum(1 for r in results if r.status == "blocked"),
            failed=sum(1 for r in results if r.status == "failed"),
            extraction_mode=run_mode,
            model_used=model_used,
            total_prompt_tokens=sum(r.token_usage.prompt_tokens for r in results),
            total_completion_tokens=sum(r.token_usage.completion_tokens for r in results),
            total_tokens=sum(r.token_usage.total_tokens for r in results),
            total_cost_usd=round(sum(r.token_usage.estimated_cost_usd for r in results), 6),
            duration_seconds=total_duration,
            output_json_path=str(json_out) if export_files else None,
            output_csv_path=str(csv_out) if export_files else None,
        )

        # Step 12: Persist to SQLite and export JSON/CSV
        if export_files:
            _notify("Step 12/12: Saving JSON and CSV reports...", 0.94)
            export_json(results, json_out, metadata=summary.model_dump(mode="json"))
            export_csv(results, csv_out)

        if persist_db:
            try:
                from backend.database import Database

                db = Database(self.settings.database_path)
                db.save_run(summary, results)
            except Exception as exc:
                logger.warning("Failed to persist run to SQLite: %s", exc)

        _notify(
            f"[{run_id}] Completed in {total_duration:.1f}s — "
            f"{summary.succeeded} succeeded, {summary.partial} partial, "
            f"{summary.blocked} blocked, {summary.failed} failed.",
            1.0,
        )
        return ExtractionRunResult(summary=summary, companies=results)

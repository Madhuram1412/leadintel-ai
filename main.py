"""LeadIntel AI — CLI entry point for autonomous extraction and FastAPI backend server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent.workflow import LeadIntelWorkflow
from utils.config import DEFAULT_TEST_DOMAINS, get_settings
from utils.logger import get_logger

logger = get_logger("leadintel.main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LeadIntel AI — Autonomous Company Intelligence & Lead Enrichment Agent"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_TEST_DOMAINS,
        help="One or more company domains to research (default: postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum pages to crawl per domain (default from .env or 6).",
    )
    parser.add_argument(
        "--no-playwright",
        action="store_true",
        help="Disable Playwright browser automation and use httpx directly.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM API providers and run grounded extractive fallback mode.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Custom output path for JSON report (default: outputs/output.json).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Custom output path for CSV report (default: outputs/output.csv).",
    )
    parser.add_argument(
        "--serve-api",
        action="store_true",
        help="Launch the FastAPI backend server instead of running a CLI extraction.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()

    if args.serve_api:
        import uvicorn

        logger.info("Starting LeadIntel AI FastAPI backend on %s:%d", settings.api_host, settings.api_port)
        uvicorn.run(
            "backend.api:app",
            host=settings.api_host,
            port=settings.api_port,
            reload=False,
        )
        return 0

    logger.info("Starting LeadIntel AI autonomous run for domains: %s", ", ".join(args.domains))
    workflow = LeadIntelWorkflow(settings=settings)
    result = workflow.run(
        domains=args.domains,
        use_playwright=False if args.no_playwright else None,
        max_pages=args.max_pages,
        prefer_llm=not args.no_llm,
        verify_dns=True,
        persist_db=True,
        export_files=True,
        output_json_path=args.output_json,
        output_csv_path=args.output_csv,
    )

    s = result.summary
    print("\n" + "=" * 68)
    print(f"LeadIntel AI Run Complete: {s.run_id}")
    print("=" * 68)
    print(f"Domains Requested : {s.total_domains}")
    print(f"Succeeded / Partial / Blocked / Failed : {s.succeeded} / {s.partial} / {s.blocked} / {s.failed}")
    print(f"Extraction Mode   : {s.extraction_mode} (model: {s.model_used})")
    print(f"Total API Tokens  : {s.total_tokens:,} (prompt: {s.total_prompt_tokens:,}, completion: {s.total_completion_tokens:,})")
    print(f"Estimated Cost    : ${s.total_cost_usd:.6f}")
    print(f"Duration          : {s.duration_seconds:.1f}s")
    print(f"JSON Output       : {s.output_json_path}")
    print(f"CSV Output        : {s.output_csv_path}")
    print("-" * 68)
    for c in result.companies:
        print(
            f"  • {c.domain:<18} | status={c.status:<7} | conf={c.confidence_score:.2f} | "
            f"pages={c.pages_crawled_count} | emails={len(c.public_emails)} | "
            f"linkedin={len(c.linkedin_urls)} | leaders={len(c.leadership)}"
        )
    print("=" * 68 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
